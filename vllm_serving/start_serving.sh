# # export CUDA_VISIBLE_DEVICES="0"
# model_path="/Data/public/Qwen2.5-7B-Instruct-AWQ"
# timestamp=$(date +%Y%m%d_%H%M%S)

# nohup vllm serve "${model_path}" \
#     --config ./producer.yaml \
#     > "producer_${timestamp}.log" 2>&1 &

# # export CUDA_VISIBLE_DEVICES="1"
# nohup vllm serve "${model_path}" \
#     --config ./consumer.yaml \
#     > "consumer_${timestamp}.log" 2>&1 &

# echo -e "Server Started at PID: $!"
# echo -e "Log file at ${timestamp}.log"


echo "🚧🚧 Warning: The usage of disaggregated prefill is experimental and subject to change 🚧🚧"
sleep 1


MODEL_NAME="/Data/public/Qwen2.5-7B-Instruct-AWQ"

# Trap the SIGINT signal (triggered by Ctrl+C)
trap 'cleanup' INT

# Cleanup function
cleanup() {
    echo "Caught Ctrl+C, cleaning up..."
    # Cleanup commands
    pgrep python | xargs kill -9
    pkill -f python
    echo "Cleanup complete. Exiting."
    exit 0
}

start_heartbeat() {
    while true; do
        curl -s -X POST http://localhost:8170/v1/completions \
            -H "Content-Type: application/json" \
            -d '{"model": "'"$model_path"'", "prompt": "Hello", "max_tokens": 3}' > /dev/null
        sleep 300
    done
}

export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')

# install quart first -- required for disagg prefill proxy serve
if python3 -c "import quart" &> /dev/null; then
    echo "Quart is already installed."
else
    echo "Quart is not installed. Installing..."
    python3 -m pip install quart
fi 

# a function that waits vLLM server to start
wait_for_server() {
  local port=$1
  timeout 300 bash -c "
    until curl -s localhost:${port}/v1/completions > /dev/null; do
      sleep 1
    done" && return 0 || return 1
}


# You can also adjust --kv-ip and --kv-port for distributed inference.

# prefilling instance, which is the KV producer
CUDA_VISIBLE_DEVICES=1 vllm serve $MODEL_NAME \
    --config ./producer.yaml &

# decoding instance, which is the KV consumer
CUDA_VISIBLE_DEVICES=3 vllm serve $MODEL_NAME \
    --config ./consumer.yaml &

# wait until prefill and decode instances are ready
wait_for_server 8150
wait_for_server 8160

python disagg_prefill_proxy_server.py &

sleep 10

start_heartbeat &


# curl -X POST -s http://localhost:8170/v1/completions \
# -H "Content-Type: application/json" \
# -d '{
# "model": "/Data/public/Qwen2.5-7B-Instruct-AWQ",
# "prompt": "San Francisco is a"
# }'

# curl -X POST -s http://localhost:8190/v1/completions \
# -H "Content-Type: application/json" \
# -d '{
# "model": "/Data/public/Qwen2.5-3B-Instruct-AWQ",
# "prompt": "San Francisco is a"
# }'
