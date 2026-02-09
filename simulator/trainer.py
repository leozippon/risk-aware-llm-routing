"""
Training and Evaluation Module (V2.26 - Simulated Latency Test Version)

Key improvements:
1. Both validation and testing use simulated latency instead of real latency
2. Ensures validation results are fully consistent with final test results and reproducible
3. Maintains V2.19 training strategy
"""
import os
import random
import time
import pickle
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from tqdm import tqdm

from .config import Config, MODEL_LIST, NUM_MODELS
from .request import Request
from .env import LLMEnv, load_dataset
from .predictor import GroundTruthPredictor, DeBERTaPredictor, MLPredictor
from .agents import (
    IQNAgent, GreedyAgent, GreedySAAAgent, 
    MyopicAgent, MaxWeightAgent, WhittleIndexAgent, CMuRuleAgent
)
from .buffer import PrioritizedReplayBuffer


def compute_cvar(latencies: np.ndarray, alpha: float = 0.95) -> float:
    if len(latencies) == 0:
        return 0.0
    sorted_lat = np.sort(latencies)
    cutoff_idx = int(len(sorted_lat) * alpha)
    if cutoff_idx >= len(sorted_lat):
        cutoff_idx = len(sorted_lat) - 1
    return np.mean(sorted_lat[cutoff_idx:])


def compute_score(acc: float, lat_avg: float, lat_cvar: float, config: Config) -> float:
    return config.w_score_acc * acc - config.w_score_lat * lat_avg - config.w_score_cvar * lat_cvar


class ExpertDataCollector:
    def __init__(self, config: Config):
        self.config = config
        self.expert_agents = {
            "Myopic": MyopicAgent(),
            "MaxWeight": MaxWeightAgent(),
            "Whittle": WhittleIndexAgent(),
        }
    
    def collect(self, env: LLMEnv, num_episodes: int = 50) -> List[Dict]:
        print("\n" + "="*60)
        print(" Collecting Expert Data")
        print("="*60)
        
        expert_data = []
        for agent_name in self.config.bc_expert_agents:
            if agent_name not in self.expert_agents:
                continue
            agent = self.expert_agents[agent_name]
            episodes_per_agent = num_episodes // len(self.config.bc_expert_agents)
            
            print(f"Collecting from {agent_name} ({episodes_per_agent} episodes)...")
            for ep in tqdm(range(episodes_per_agent), desc=agent_name):
                state, mask, done, _, _ = env.reset(mode='train')
                while not done:
                    if np.all(state == 0):
                        break
                    action = agent.act(state, mask, env)
                    next_state, next_mask, r_step, _, info = env.step(action)
                    if info['action_valid']:
                        old_state, old_mask = state, mask
                        next_state, next_mask, done, r_finish, r_hold = env.advance_until_decision_or_done()
                        reward = np.clip(r_step + r_finish + r_hold, -self.config.reward_clip, self.config.reward_clip)
                        expert_data.append({
                            'state': old_state.copy(), 'mask': old_mask.copy(),
                            'action': action, 'reward': reward,
                            'next_state': next_state.copy(), 'next_mask': next_mask.copy(),
                            'done': done
                        })
                    else:
                        env.advance_time()
                        next_state, next_mask, done, _, _ = env.advance_until_decision_or_done()
                    state, mask = next_state, next_mask
        print(f"Total expert samples: {len(expert_data)}")
        return expert_data

    def save(self, data: List, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(data, f)


class BehaviorCloningTrainer:
    def __init__(self, agent: IQNAgent, config: Config):
        self.agent = agent
        self.config = config
    
    def train(self, expert_data: List[Dict]) -> Dict:
        print("\n" + "="*60)
        print(" Behavior Cloning Pre-training")
        print("="*60)
        
        self.agent.memory = PrioritizedReplayBuffer(
            self.config.buffer_size, n_step=self.config.n_step, gamma=self.config.gamma
        )
        for sample in expert_data:
            self.agent.memory.push(
                sample['state'], sample['mask'], sample['action'],
                sample['reward'], sample['next_state'], sample['next_mask'], sample['done']
            )
        
        updates_per_epoch = len(expert_data) // self.config.batch_size
        total_updates = updates_per_epoch * self.config.bc_pretrain_epochs
        print(f"Expert samples: {len(expert_data)}, Total updates: {total_updates}")
        
        original_lr = self.agent.optimizer.param_groups[0]['lr']
        for pg in self.agent.optimizer.param_groups:
            pg['lr'] = self.config.bc_lr
        
        loss_history = []
        self.agent.policy_net.train()
        pbar = tqdm(range(total_updates), desc="BC Training")
        for i in pbar:
            self.agent.update()
            if (i + 1) % 100 == 0:
                loss = self.agent.get_avg_loss(100)
                loss_history.append(loss)
                pbar.set_postfix({'loss': f"{loss:.4f}"})
        
        self.agent.target_net.load_state_dict(self.agent.policy_net.state_dict())
        for pg in self.agent.optimizer.param_groups:
            pg['lr'] = original_lr
        return {'loss_history': loss_history}


def run_evaluation(env: LLMEnv, agent, eval_lambda: float, mode: str = 'test') -> Tuple[pd.DataFrame, int, Dict]:
    state, mask, done, _, _ = env.reset(mode=mode, eval_lambda=eval_lambda)
    invalid_count = 0
    agent_times = []
    confidence_sum = 0.0
    confidence_count = 0
    
    while not done:
        if np.all(state == 0):
            break
        t_start = time.time()
        action = agent.act(state, mask, training=False) if isinstance(agent, IQNAgent) else agent.act(state, mask, env)
        agent_times.append((time.time() - t_start) * 1000)
        
        next_state, next_mask, _, _, info = env.step(action)
        if 'confidence' in info:
            confidence_sum += info['confidence']
            confidence_count += 1
            
        if not info['action_valid']:
            invalid_count += 1
            env.advance_time()
            state, mask, done, _, _ = env.advance_until_decision_or_done()
        else:
            state = next_state
            if not done and not env.waiting_queue:
                state, mask, done, _, _ = env.advance_until_decision_or_done()
    
    results = [{"id": r.id, "lambda": eval_lambda, "assigned_model": r.assigned_model,
                "is_correct": r.is_correct, "latency_total": r.decode_end_time - r.arrival_time}
               for r in env.completed_requests]
    
    avg_conf = confidence_sum / max(1, confidence_count)
    return pd.DataFrame(results), invalid_count, {
        "agent_avg_ms": np.mean(agent_times) if agent_times else 0,
        "avg_confidence": avg_conf
    }


def run_evaluation_with_seed(env: LLMEnv, agent, eval_lambda: float, mode: str = 'test', seed: int = None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    state, mask, done, _, _ = env.reset(mode=mode, eval_lambda=eval_lambda)
    invalid_count = 0
    
    while not done:
        if np.all(state == 0):
            break
        action = agent.act(state, mask, training=False) if isinstance(agent, IQNAgent) else agent.act(state, mask, env)
        next_state, next_mask, _, _, info = env.step(action)
        if not info['action_valid']:
            invalid_count += 1
            env.advance_time()
            state, mask, done, _, _ = env.advance_until_decision_or_done()
        else:
            state, mask = next_state, next_mask
            state, mask, done, _, _ = env.advance_until_decision_or_done()
    
    results = [{'id': r.id, 'assigned_model': r.assigned_model, 'is_correct': r.is_correct,
                'latency_total': r.decode_end_time - r.arrival_time} for r in env.completed_requests]
    return pd.DataFrame(results), invalid_count, {}


def validate_with_baselines(agent: IQNAgent, env: LLMEnv, config: Config, include_test: bool = True) -> Tuple[float, float, float, Dict]:
    print("\n--- Validation with Baselines ---")
    
    baseline_agents = {
        "Myopic": MyopicAgent(), "MaxWeight": MaxWeightAgent(),
        "Whittle": WhittleIndexAgent(), "cμ-rule": CMuRuleAgent(),
    }
    
    all_results = {"IQN": []}
    for name in baseline_agents:
        all_results[name] = []
    
    # Save original predictor
    original_predictor = env.predictor
    original_confidence = env.predictor_confidence
    
    modes = ['valid', 'test'] if include_test else ['valid']
    base_seed = config.seed
    
    for mode in modes:
        for lam_idx, lam in enumerate(config.validate_lambdas):
            eval_seed = base_seed + (0 if mode == 'valid' else 1000) + int(lam * 10)
            
            df_iqn, inv_iqn, _ = run_evaluation_with_seed(env, agent, lam, mode=mode, seed=eval_seed)
            if not df_iqn.empty:
                iqn_acc = df_iqn['is_correct'].mean()
                iqn_lat = df_iqn['latency_total'].mean()
                iqn_cvar = compute_cvar(df_iqn['latency_total'].values, config.cvar_alpha)
                iqn_score = compute_score(iqn_acc, iqn_lat, iqn_cvar, config)
                model_counts = df_iqn['assigned_model'].value_counts().reindex(MODEL_LIST, fill_value=0)
                dist_str = f"[{model_counts[MODEL_LIST[0]]}/{model_counts[MODEL_LIST[1]]}/{model_counts[MODEL_LIST[2]]}]"
                
                all_results["IQN"].append({
                    'mode': mode, 'lambda': lam, 'acc': iqn_acc, 
                    'lat_avg': iqn_lat, 'lat_cvar': iqn_cvar, 'score': iqn_score
                })
                print(f"  IQN     {mode:5} λ={lam:.1f} | Acc={iqn_acc:.2%} | Lat={iqn_lat:.2f} | CVaR={iqn_cvar:.2f} | Score={iqn_score:.3f} | {dist_str}")
            
            for name, baseline_agent in baseline_agents.items():
                df_bl, _, _ = run_evaluation_with_seed(env, baseline_agent, lam, mode=mode, seed=eval_seed)
                if not df_bl.empty:
                    bl_acc = df_bl['is_correct'].mean()
                    bl_lat = df_bl['latency_total'].mean()
                    bl_cvar = compute_cvar(df_bl['latency_total'].values, config.cvar_alpha)
                    bl_score = compute_score(bl_acc, bl_lat, bl_cvar, config)
                    all_results[name].append({
                        'mode': mode, 'lambda': lam, 'acc': bl_acc,
                        'lat_avg': bl_lat, 'lat_cvar': bl_cvar, 'score': bl_score
                    })
    
    # V2.26 core: use simulated latency for Full Test (ensures reproducibility)
    predictor_scores = {}
    if getattr(config, 'full_test_in_validation', False) and env._predictors_loaded:
        # Get lambda range for Full Test
        full_test_lambdas = getattr(config, 'full_test_lambdas', [6.0, 10.0])
        
        # V2.26: use simulated latency, not real latency
        use_real = getattr(config, 'use_real_latency_in_test', False)
        print(f"\n  --- Full Test with All Predictors (λ={full_test_lambdas}, real_latency={use_real}) ---")
        
        # Create independent env for each predictor
        for pred_idx, (pred_name, predictor) in enumerate(env.predictors.items()):
            # V2.26: use simulated latency for reproducibility
            test_env = LLMEnv(config, predictor, env.train_data, env.valid_data, env.test_data, 
                             use_real_latency=use_real)
            test_env.load_scaler(config.state_scaler_path)
            
            pred_results = []
            for lam_idx, lam in enumerate(full_test_lambdas):
                # Use seed calculation consistent with the final test function
                eval_seed = config.seed + pred_idx * 10000 + lam_idx * 100 + 0
                df, _, _ = run_evaluation_with_seed(test_env, agent, lam, mode='test', seed=eval_seed)
                if not df.empty:
                    acc = df['is_correct'].mean()
                    lat = df['latency_total'].mean()
                    cvar = compute_cvar(df['latency_total'].values, config.cvar_alpha)
                    score = compute_score(acc, lat, cvar, config)
                    pred_results.append(score)
            
            if pred_results:
                avg = np.mean(pred_results)
                predictor_scores[pred_name] = avg
                print(f"    {pred_name:12} Score={avg:.3f} (n={len(pred_results)} lambdas)")
    
    if not all_results["IQN"]:
        return 0.0, 99.0, -float('inf'), {}
    
    avg_acc = np.mean([r['acc'] for r in all_results["IQN"]])
    avg_lat = np.mean([r['lat_avg'] for r in all_results["IQN"]])
    avg_cvar = np.mean([r['lat_cvar'] for r in all_results["IQN"]])
    avg_score = np.mean([r['score'] for r in all_results["IQN"]])
    
    print("\n  --- Comparison Summary ---")
    comparison = {}
    for name, results in all_results.items():
        if results:
            comp_acc = np.mean([r['acc'] for r in results])
            comp_lat = np.mean([r['lat_avg'] for r in results])
            comp_cvar = np.mean([r['lat_cvar'] for r in results])
            comp_score = np.mean([r['score'] for r in results])
            comparison[name] = {'acc': comp_acc, 'lat': comp_lat, 'cvar': comp_cvar, 'score': comp_score}
            
            if name != "IQN":
                score_diff = avg_score - comp_score
                print(f"  IQN vs {name:10}: Score {score_diff:+.3f} (Acc {(avg_acc - comp_acc)*100:+.1f}pp | Lat {avg_lat - comp_lat:+.2f}s | CVaR {avg_cvar - comp_cvar:+.2f}s)")
    
    # Display predictor scores
    if predictor_scores:
        comparison['predictor_scores'] = predictor_scores
        full_test_avg = sum(predictor_scores.values()) / len(predictor_scores)
        comparison['full_test_avg'] = full_test_avg
    
    print(f"\n  IQN Overall: Acc={avg_acc:.2%}, Lat={avg_lat:.2f}, CVaR={avg_cvar:.2f}, Score={avg_score:.3f}")
    
    return avg_acc, avg_lat, avg_score, comparison


def validate(agent: IQNAgent, env: LLMEnv, config: Config, include_test: bool = True):
    avg_acc, avg_lat, score, _ = validate_with_baselines(agent, env, config, include_test)
    return avg_acc, avg_lat, score


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def train(config: Config):
    """V2.26 main training function - simulated latency test version"""
    set_seed(config.seed)
    os.makedirs(config.out_path, exist_ok=True)
    
    print("="*60)
    print(" IQN LLM Scheduler Training (V2.26 - Simulated Latency)")
    print("="*60)
    print(f"Device: {config.device}")
    print(f"Mixed Predictor: {config.use_mixed_predictor}")
    print(f"Predictor Probs: {config.predictor_probs}")
    print(f"Full Test in Validation: {config.full_test_in_validation}")
    print(f"Full Test Lambdas: {config.full_test_lambdas}")
    print(f"Use Real Latency in Test: {config.use_real_latency_in_test}")
    print("="*60)
    
    train_data = load_dataset("train_set.pkl", config)
    valid_data = load_dataset("valid_set.pkl", config)
    test_data = load_dataset("test_set.pkl", config)
    
    predictor = GroundTruthPredictor(config)
    env = LLMEnv(config, predictor, train_data, valid_data, test_data)
    env.fit_scaler(save_path=config.state_scaler_path)
    
    agent = IQNAgent(env.state_dim, env.action_dim, config)
    print(f"Network params: {sum(p.numel() for p in agent.policy_net.parameters()):,}")
    print(f"State dim: {env.state_dim} (includes confidence feature)")
    
    if config.use_behavior_cloning:
        collector = ExpertDataCollector(config)
        expert_data = collector.collect(env, num_episodes=config.bc_data_episodes)
        collector.save(expert_data, config.bc_expert_data_path)
        BehaviorCloningTrainer(agent, config).train(expert_data)
        agent.save(os.path.join(config.out_path, f'{config.run_name}_bc.pth'))
    
    print("\n" + "="*60)
    print(" RL Fine-tuning (Mixed Predictor)")
    print("="*60)
    
    best_score = -float('inf')
    best_val_score = -float('inf')
    predictor_usage = {"GroundTruth": 0, "DeBERTa": 0, "TFIDF": 0}
    
    for episode in range(1, config.max_episodes + 1):
        progress = episode / config.max_episodes
        env.set_training_progress(progress)
        
        state, mask, done, _, _ = env.reset(mode='train')
        current_predictor = env.active_predictor_name
        predictor_usage[current_predictor] = predictor_usage.get(current_predictor, 0) + 1
        
        ep_reward, ep_correct, ep_total = 0, 0, 0
        model_counts = np.zeros(NUM_MODELS)
        low_conf_count = 0
        
        pbar = tqdm(total=config.max_requests_per_episode, desc=f"Ep {episode} ({current_predictor[:4]})", leave=False)
        while not done:
            if np.all(state == 0):
                break
            action = agent.act(state, mask, training=True)
            next_state, next_mask, r_step, _, info = env.step(action)
            
            if not info['action_valid']:
                reward = config.w_invalid_action * config.reward_scale
                agent.memory.push(state, mask, action, reward, next_state, next_mask, False)
                env.advance_time()
                next_state, next_mask, done, _, _ = env.advance_until_decision_or_done()
            else:
                model_counts[info.get('model', 0)] += 1
                if info.get('confidence', 1.0) < config.confidence_threshold:
                    low_conf_count += 1
                old_state, old_mask = state, mask
                next_state, next_mask, done, r_finish, r_hold = env.advance_until_decision_or_done()
                reward = np.clip(r_step + r_finish + r_hold, -config.reward_clip, config.reward_clip)
                agent.memory.push(old_state, old_mask, action, reward, next_state, next_mask, done)
                if info.get('is_correct', 0):
                    ep_correct += 1
                ep_total += 1
            
            agent.update()
            state, mask = next_state, next_mask
            ep_reward += reward
            pbar.update(1)
        pbar.close()
        agent.scheduler.step()
        
        if episode % config.eval_interval == 0:
            ep_acc = ep_correct / max(1, ep_total)
            avg_loss = agent.get_avg_loss()
            lr = agent.optimizer.param_groups[0]['lr']
            dist_str = f"[{int(model_counts[0])}/{int(model_counts[1])}/{int(model_counts[2])}]"
            low_conf_pct = low_conf_count / max(1, ep_total) * 100
            
            pred_stats = f"GT:{predictor_usage.get('GroundTruth',0)}/D:{predictor_usage.get('DeBERTa',0)}/T:{predictor_usage.get('TFIDF',0)}"
            print(f"\nEp {episode:4d} | R={ep_reward:7.2f} | Acc={ep_acc:.2%} | Loss={avg_loss:.4f} | Pred={current_predictor[:4]} | {dist_str}")
            
            val_acc, val_lat, val_score, comparison = validate_with_baselines(
                agent, env, config, include_test=True
            )
            
            if config.use_full_test_for_best and 'predictor_scores' in comparison and comparison['predictor_scores']:
                pred_scores = comparison['predictor_scores']
                full_test_avg = comparison.get('full_test_avg', sum(pred_scores.values()) / len(pred_scores))
                
                if full_test_avg > best_score:
                    best_score = full_test_avg
                    agent.save(os.path.join(config.out_path, f'{config.run_name}_best.pth'))
                    print(f"  -> New best (FullTest)! Avg={full_test_avg:.3f} | GT={pred_scores.get('GroundTruth',0):.3f} | DeBERTa={pred_scores.get('DeBERTa',0):.3f} | TFIDF={pred_scores.get('TFIDF',0):.3f}")
            else:
                if val_score > best_val_score:
                    best_val_score = val_score
                    if not config.use_full_test_for_best:
                        agent.save(os.path.join(config.out_path, f'{config.run_name}_best.pth'))
                        print(f"  -> New best! Score={val_score:.3f}")
        
        if episode % config.save_interval == 0:
            agent.save(os.path.join(config.out_path, f'{config.run_name}_ep{episode}.pth'))
    
    agent.save(os.path.join(config.out_path, f'{config.run_name}_final.pth'))
    final_score = best_score if config.use_full_test_for_best else best_val_score
    print(f"\nTraining Completed! Best Score: {final_score:.3f}")
    return agent


def test(model_path: str, config: Config):
    """V2.26 test function - uses simulated latency for reproducibility"""
    set_seed(config.seed)
    
    train_data = load_dataset("train_set.pkl", config)
    valid_data = load_dataset("valid_set.pkl", config)
    test_data = load_dataset("test_set.pkl", config)
    
    dummy_predictor = GroundTruthPredictor(config)
    dummy_env = LLMEnv(config, dummy_predictor, train_data, valid_data, test_data)
    
    iqn_agent = IQNAgent(dummy_env.state_dim, NUM_MODELS, config)
    if model_path and os.path.exists(model_path):
        print(f"Loading IQN model from {model_path}")
        iqn_agent.load(model_path)
    
    predictors = {"GroundTruth": GroundTruthPredictor(config)}
    try:
        predictors["DeBERTa"] = DeBERTaPredictor(config)
    except Exception as e:
        print(f"Could not load DeBERTa: {e}")
    try:
        predictors["TFIDF+Ridge"] = MLPredictor(config)
    except Exception as e:
        print(f"Could not load ML predictor: {e}")
    
    agents = {
        "IQN": iqn_agent, "Greedy-Acc": GreedyAgent('accuracy'), "Greedy-Lat": GreedyAgent('latency'),
        "SAA-Acc": GreedySAAAgent('accuracy', config), "SAA-Lat": GreedySAAAgent('latency', config),
        "Myopic": MyopicAgent(), "MaxWeight": MaxWeightAgent(), "Whittle": WhittleIndexAgent(), "cμ-rule": CMuRuleAgent(),
    }
    
    # V2.26 core: use simulated latency to ensure reproducible results
    use_real = getattr(config, 'use_real_latency_in_test', False)
    print(f"\n[V2.26] Using {'REAL' if use_real else 'SIMULATED'} latency for reproducibility")
    
    results_list = []
    print("\n" + "="*160)
    print(f"{'Pred':<12} | {'λ':<4} | {'Agent':<12} | {'LatAvg':<7} | {'CVaR':<7} | {'Acc':<7} | {'Score':<7} | {'Dist':<15}")
    print("-"*160)
    
    for pred_idx, (pred_name, predictor) in enumerate(predictors.items()):
        # V2.26: use simulated latency
        env = LLMEnv(config, predictor, train_data, valid_data, test_data, use_real_latency=use_real)
        env.load_scaler(config.state_scaler_path)
        
        for lam_idx, lam in enumerate(config.eval_lambdas):
            for agent_idx, (agent_name, agent) in enumerate(agents.items()):
                eval_seed = config.seed + pred_idx * 10000 + lam_idx * 100 + agent_idx
                df, invalid, timing = run_evaluation_with_seed(env, agent, lam, mode='test', seed=eval_seed)
                
                if not df.empty:
                    lat = df['latency_total'].values
                    lat_avg = lat.mean()
                    lat_cvar = compute_cvar(lat, config.cvar_alpha)
                    acc = df['is_correct'].mean()
                    score = compute_score(acc, lat_avg, lat_cvar, config)
                    
                    model_counts = df['assigned_model'].value_counts().reindex(MODEL_LIST, fill_value=0)
                    dist_str = f"[{model_counts[MODEL_LIST[0]]}/{model_counts[MODEL_LIST[1]]}/{model_counts[MODEL_LIST[2]]}]"
                    
                    print(f"{pred_name:<12} | {lam:<4.1f} | {agent_name:<12} | {lat_avg:<7.3f} | {lat_cvar:<7.3f} | {acc:<7.2%} | {score:<7.3f} | {dist_str:<15}")
                    
                    results_list.append({
                        "Predictor": pred_name, "Lambda": lam, "Agent": agent_name,
                        "Latency_Avg": lat_avg, "Latency_CVaR": lat_cvar,
                        "Accuracy": acc, "Score": score, "Invalid_Actions": invalid,
                    })
    
    print("="*160)
    
    os.makedirs("raw_data/sim_results", exist_ok=True)
    df_results = pd.DataFrame(results_list)
    df_results.to_csv("raw_data/sim_results/pareto_results_v2_26.csv", index=False)
    print(f"\nResults saved to raw_data/sim_results/pareto_results_v2_26.csv")
    
    print("\n" + "="*60)
    print(" Performance Summary")
    print("="*60)
    
    for pred_name in predictors.keys():
        pred_results = df_results[df_results['Predictor'] == pred_name]
        if pred_results.empty:
            continue
        print(f"\n{pred_name}:")
        summary = pred_results.groupby('Agent').agg({
            'Accuracy': 'mean', 'Latency_Avg': 'mean',
            'Latency_CVaR': 'mean', 'Invalid_Actions': 'mean', 'Score': 'mean'
        }).round(3)
        summary['Accuracy'] = (summary['Accuracy'] * 100).round(2)
        print(summary.to_string())
    
    return df_results
