# Reference: https://github.com/LiveCodeBench/
import json
import zlib
import pickle
import base64
import tempfile
from enum import Enum
from datetime import datetime
from dataclasses import dataclass
import pandas as pd
from tqdm import tqdm


# borrowed and extended from
# https://github.com/Naman-ntc/codescratch/blob/main/evaluation/bigcode-evaluation-harness/lm_eval/tasks/custom_metrics/apps_custom_metrics/utils.py

import os
import sys
import gc

sys.set_int_max_str_digits(50000)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed


import numpy as np
from tqdm import tqdm

import ast
import json
import sys
import faulthandler
import platform

# used for debugging to time steps
from datetime import datetime

# to run the solution files we're using a timing based approach
import signal

import numpy as np

from io import StringIO

# used for testing the code that reads from input
from unittest.mock import patch, mock_open

# from pyext import RuntimeModule
from types import ModuleType

from enum import Enum
from decimal import Decimal
import time

import_string = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(5000)\n"


def truncatefn(s, length=300):
    if isinstance(s, str):
        pass
    else:
        s = str(s)
    if len(s) <= length:
        return s

    return s[: length // 2] + "...(truncated) ..." + s[-length // 2 :]


class CODE_TYPE(Enum):
    call_based = 0
    standard_input = 1


# stuff for setting up signal timer
class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    print("timeout occured: alarm went off")
    raise TimeoutException


# used to capture stdout as a list
# from https://stackoverflow.com/a/16571630/6416660
# alternative use redirect_stdout() from contextlib
class Capturing(list):
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = StringIO()
        # Make closing the StringIO a no-op
        self._stringio.close = lambda x: 1
        return self

    def __exit__(self, *args):
        self.append(self._stringio.getvalue())
        del self._stringio  # free up some memory
        sys.stdout = self._stdout


def clean_if_name(code: str) -> str:
    try:
        astree = ast.parse(code)
        last_block = astree.body[-1]
        if isinstance(last_block, ast.If):
            condition = last_block.test
            if ast.unparse(condition).strip() == "__name__ == '__main__'":
                code = (
                    ast.unparse(astree.body[:-1]) + "\n" + ast.unparse(last_block.body)  # type: ignore
                )
    except:
        pass

    return code


def make_function(code: str) -> str:
    try:
        import_stmts = []
        all_other_stmts = []
        astree = ast.parse(code)
        for stmt in astree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                import_stmts.append(stmt)
            else:
                all_other_stmts.append(stmt)

        function_ast = ast.FunctionDef(
            name="wrapped_function",
            args=ast.arguments(
                posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
            ),
            body=all_other_stmts,
            decorator_list=[],
            lineno=-1,
        )
        main_code = (
            import_string
            + "\n"
            + ast.unparse(import_stmts)  # type: ignore
            + "\n"
            + ast.unparse(function_ast)  # type: ignore
        )
        return main_code
    except Exception as e:
        return code


def call_method(method, inputs):

    if isinstance(inputs, list):
        inputs = "\n".join(inputs)

    inputs_line_iterator = iter(inputs.split("\n"))

    # sys.setrecursionlimit(10000)

    # @patch('builtins.input', side_effect=inputs.split("\n"))
    @patch("builtins.open", mock_open(read_data=inputs))
    @patch("sys.stdin", StringIO(inputs))
    @patch("sys.stdin.readline", lambda *args: next(inputs_line_iterator))
    @patch("sys.stdin.readlines", lambda *args: inputs.split("\n"))
    @patch("sys.stdin.read", lambda *args: inputs)
    # @patch('sys.stdout.write', print)
    def _inner_call_method(_method):
        try:
            return _method()
        except SystemExit as e:
            pass
        finally:
            pass

    return _inner_call_method(method)


def get_function(compiled_sol, fn_name: str):  # type: ignore
    try:
        assert hasattr(compiled_sol, fn_name)
        return getattr(compiled_sol, fn_name)
    except Exception as e:
        return


def compile_code(code: str, timeout: int):
    signal.alarm(timeout)
    try:
        tmp_sol = ModuleType("tmp_sol", "")
        exec(code, tmp_sol.__dict__)
        if "class Solution" in code:
            # leetcode wraps solutions in `Solution`
            # this is a hack to check if it is leetcode solution or not
            # currently livecodebench only supports LeetCode but
            # else condition allows future extensibility to other platforms
            compiled_sol = tmp_sol.Solution()
        else:
            # do nothing in the other case since function is accesible
            compiled_sol = tmp_sol

        assert compiled_sol is not None
    finally:
        signal.alarm(0)

    return compiled_sol


def convert_line_to_decimals(line: str) -> tuple[bool, list[Decimal]]:
    try:
        decimal_line = [Decimal(elem) for elem in line.split()]
    except:
        return False, []
    return True, decimal_line


def get_stripped_lines(val: str):
    ## you don't want empty lines to add empty list after splitlines!
    val = val.strip()

    return [val_line.strip() for val_line in val.split("\n")]


def grade_call_based(
    code: str, all_inputs: list, all_outputs: list, fn_name: str, timeout: int
):
    # call-based clean up logic
    # need to wrap in try-catch logic after to catch the correct errors, but for now this is fine.
    code = import_string + "\n\n" + code
    compiled_sol = compile_code(code, timeout)

    if compiled_sol is None:
        return

    method = get_function(compiled_sol, fn_name)

    if method is None:
        return

    all_inputs = [
        [json.loads(line) for line in inputs.split("\n")] for inputs in all_inputs
    ]

    all_outputs = [json.loads(output) for output in all_outputs]

    total_execution = 0
    all_results = []
    for idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
        signal.alarm(timeout)
        faulthandler.enable()
        try:
            # can lock here so time is useful
            start = time.time()
            prediction = method(*gt_inp)
            total_execution += time.time() - start
            signal.alarm(0)

            # don't penalize model if it produces tuples instead of lists
            # ground truth sequences are not tuples
            if isinstance(prediction, tuple):
                prediction = list(prediction)

            tmp_result = prediction == gt_out

            # handle floating point comparisons

            all_results.append(tmp_result)

            if not tmp_result:
                return all_results, {
                    "output": truncatefn(prediction),
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                    "error_code": -2,
                    "error_message": "Wrong Answer",
                }
        except Exception as e:
            signal.alarm(0)
            if "timeoutexception" in repr(e).lower():
                all_results.append(-3)
                return all_results, {
                    "error": repr(e),
                    "error_code": -3,
                    "error_message": "Time Limit Exceeded",
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                }
            else:
                all_results.append(-4)
                return all_results, {
                    "error": repr(e),
                    "error_code": -4,
                    "error_message": "Runtime Error",
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                }

        finally:
            signal.alarm(0)
            faulthandler.disable()

    return all_results, {"execution time": total_execution}


def grade_stdio(
    code: str,
    all_inputs: list,
    all_outputs: list,
    timeout: int,
):
    ## runtime doesn't interact well with __name__ == '__main__'
    code = clean_if_name(code)

    ## we wrap the given code inside another function
    code = make_function(code)

    compiled_sol = compile_code(code, timeout)
    if compiled_sol is None:
        return

    method = get_function(compiled_sol, "wrapped_function")

    if method is None:
        return

    all_results = []
    total_execution_time = 0
    for idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
        signal.alarm(timeout)
        faulthandler.enable()

        signal.alarm(timeout)
        with Capturing() as captured_output:
            try:
                start = time.time()
                call_method(method, gt_inp)
                total_execution_time += time.time() - start
                # reset the alarm
                signal.alarm(0)
            except Exception as e:
                signal.alarm(0)
                if "timeoutexception" in repr(e).lower():
                    all_results.append(-3)
                    return all_results, {
                        "error": repr(e),
                        "error_code": -3,
                        "error_message": "Time Limit Exceeded",
                        "inputs": truncatefn(gt_inp),
                        "expected": truncatefn(gt_out),
                    }
                else:
                    all_results.append(-4)
                    return all_results, {
                        "error": repr(e),
                        "error_code": -4,
                        "error_message": "Runtime Error",
                        "inputs": truncatefn(gt_inp),
                        "expected": truncatefn(gt_out),
                    }

            finally:
                signal.alarm(0)
                faulthandler.disable()

        prediction = captured_output[0]

        stripped_prediction_lines = get_stripped_lines(prediction)
        stripped_gt_out_lines = get_stripped_lines(gt_out)

        ## WA happens in multiple circumstances
        ## so cache the return to make it clean!
        WA_send_args = {
            "output": truncatefn(prediction),
            "inputs": truncatefn(gt_inp),
            "expected": truncatefn(gt_out),
            "error_code": -2,
        }

        if len(stripped_prediction_lines) != len(stripped_gt_out_lines):
            all_results.append(-2)
            WA_send_args["error_message"] = "Wrong answer: mismatched output length"
            return all_results, WA_send_args

        for output_line_idx, (
            stripped_prediction_line,
            stripped_gt_out_line,
        ) in enumerate(zip(stripped_prediction_lines, stripped_gt_out_lines)):
            WA_send_args["error_message"] = (
                f"Wrong answer at {output_line_idx=}: {truncatefn(stripped_prediction_line)} != {truncatefn(stripped_gt_out_line)}"
            )

            ## CASE 1: exact match
            if stripped_prediction_line == stripped_gt_out_line:
                continue

            ## CASE 2: element-wise comparision
            ## if there are floating elements
            ## use `decimal` library for good floating point comparision
            ## otherwise gotcha: np.isclose(50000000000000000, 50000000000000001) = True
            ## note that we should always be able to convert to decimals

            success, decimal_prediction_line = convert_line_to_decimals(
                stripped_prediction_line
            )
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args
            success, decimal_gtout_line = convert_line_to_decimals(stripped_gt_out_line)
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args

            if decimal_prediction_line == decimal_gtout_line:
                continue

            all_results.append(-2)
            return all_results, WA_send_args
        all_results.append(True)

    return all_results, {"execution time": total_execution_time}


def run_test(sample, test=None, debug=False, timeout=6):
    """
    if test(generated_code) is not None it'll try to run the code.
    otherwise it'll just return an input and output pair.
    """
    signal.signal(signal.SIGALRM, timeout_handler)

    # Disable functionalities that can make destructive changes to the test.
    # max memory is set to 4GB
    # reliability_guard() # Moved to GuardedExecution context manager in check_correctness

    if debug:
        print(f"start = {datetime.now().time()}")

    try:
        in_outs = json.loads(sample["input_output"])
    except ValueError as e:
        raise e
        in_outs = None

    if in_outs:
        if in_outs.get("fn_name") is None:
            which_type = CODE_TYPE.standard_input  # Standard input
            method_name = None

        else:
            which_type = CODE_TYPE.call_based  # Call-based
            method_name = in_outs["fn_name"]

    if debug:
        print(f"loaded input_output = {datetime.now().time()}")

    if test is None:
        assert False, "should not happen: test code is none"
        return in_outs, {"error": "no test code provided"}
    elif test is not None:
        results = []
        sol = import_string
        if debug:
            print(f"loading test code = {datetime.now().time()}")

        if which_type == CODE_TYPE.call_based:
            signal.alarm(timeout)
            try:
                results, metadata = grade_call_based(
                    code=test,
                    all_inputs=in_outs["inputs"],
                    all_outputs=in_outs["outputs"],
                    fn_name=method_name,
                    timeout=timeout,
                )
                return results, metadata
            except Exception as e:
                return [-4], {
                    "error_code": -4,
                    "error_message": f"Error during testing: {e}",
                }
            finally:
                signal.alarm(0)
        elif which_type == CODE_TYPE.standard_input:
            # sol
            # if code has if __name__ == "__main__": then remove it

            signal.alarm(timeout)
            try:
                results, metadata = grade_stdio(
                    code=test,
                    all_inputs=in_outs["inputs"],
                    all_outputs=in_outs["outputs"],
                    timeout=timeout,
                )
                return results, metadata
            except Exception as e:
                return [-4], {
                    "error_code": -4,
                    "error_message": f"Error during testing: {e}",
                }
            finally:
                signal.alarm(0)


class GuardedExecution:
    def __enter__(self):
        self.backup_modules = {}
        self.backup_attributes = {}
        
        # Modules to guard
        modules_to_guard = ['os', 'shutil', 'subprocess', 'builtins', 'sys']
        
        for mod_name in modules_to_guard:
            if mod_name in sys.modules:
                self.backup_modules[mod_name] = sys.modules[mod_name]
                # Backup attributes for os and shutil as we modify them in place
                if mod_name == 'os':
                    self.backup_attributes['os'] = {}
                    for attr in ['kill', 'system', 'putenv', 'remove', 'removedirs', 'rmdir', 
                               'fchdir', 'setuid', 'fork', 'forkpty', 'killpg', 'rename', 
                               'renames', 'truncate', 'replace', 'unlink', 'fchmod', 'fchown', 
                               'chmod', 'chown', 'chroot', 'lchflags', 'lchmod', 'lchown', 
                               'getcwd', 'chdir']:
                        if hasattr(os, attr):
                            self.backup_attributes['os'][attr] = getattr(os, attr)
                
                elif mod_name == 'shutil':
                    self.backup_attributes['shutil'] = {}
                    for attr in ['rmtree', 'move', 'chown']:
                        if hasattr(shutil, attr):
                            self.backup_attributes['shutil'][attr] = getattr(shutil, attr)

        # Apply restrictions
        self._apply_restrictions()
        return self

    def _apply_restrictions(self):
        import resource
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
            resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
        except Exception:
            pass

        faulthandler.disable()

        import builtins
        # builtins.exit = None # Don't disable exit, it might break things unexpectedly
        builtins.quit = None
        
        import os
        os.environ["OMP_NUM_THREADS"] = "1"
        
        for attr in self.backup_attributes.get('os', {}):
            setattr(os, attr, None)
            
        import shutil
        for attr in self.backup_attributes.get('shutil', {}):
            setattr(shutil, attr, None)
            
        import subprocess
        subprocess.Popen = None 

        __builtins__["help"] = None

        import sys
        sys.modules["ipdb"] = None
        sys.modules["joblib"] = None
        sys.modules["resource"] = None
        sys.modules["psutil"] = None
        sys.modules["tkinter"] = None

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore attributes
        import os
        for attr, value in self.backup_attributes.get('os', {}).items():
            setattr(os, attr, value)
            
        import shutil
        for attr, value in self.backup_attributes.get('shutil', {}).items():
            setattr(shutil, attr, value)
            
        import subprocess
        import builtins
        
        if hasattr(subprocess, 'Popen'):
             # Restore if we saved it, but we didn't backup Popen explicitly in dict, 
             # usually it's fine as subprocess is re-imported or we can backup/restore it properly.
             # For now, just basic restoration.
             pass
        
        # Best effort restoration of other modules/attributes if needed
        # Ideally we wouldn't modify globals in place but it's how the original code worked
        pass

def reliability_guard(maximum_memory_bytes=None):
    # This function is now replaced by GuardedExecution context manager
    # but kept for compatibility if called elsewhere, though logic is moved.
    pass


def _temp_run(sample, generation, debug, result_file, timeout):
    res, metadata = run_test(sample, test=generation, debug=debug, timeout=timeout)
    try:
        with open(result_file, "wb") as f:
            pickle.dump((res, metadata), f)
    except Exception as e:
        if debug:
            print(f"Error writing result to file: {e}")


def check_correctness(sample, generation, timeout, debug=True):
    """Check correctness of code generation with a global timeout.
    The global timeout is to catch some extreme/rare cases not handled by the timeouts
    inside `run_test`"""

    # 解析输入输出，用于计算超时和异常时的默认返回值
    try:
        in_outs = json.loads(sample["input_output"])
    except:
        in_outs = {"inputs": []}

    # Direct execution in the current process (worker)
    # We rely on signal.alarm in run_test and reliability_guard for safety.
    # Removing the nested multiprocessing.Process significantly improves performance and stability.
    
    final_res = [-1 for _ in range(len(in_outs.get("inputs", [])))]
    final_metadata = {
        "error": "Unknown", 
        "error_code": -6, 
        "error_message": "Unknown error"
    }

    try:
        # Set a global watchdog timeout slightly larger than the cumulative test timeouts
        # to prevent infinite loops that might catch/ignore the inner signal
        total_timeout = (timeout + 1) * len(in_outs.get("inputs", [])) + 10
        signal.alarm(int(total_timeout))
        
        with GuardedExecution():
            res, metadata = run_test(sample, test=generation, debug=debug, timeout=timeout)
        
        final_res = res
        final_metadata = metadata
        
    except Exception as e:
        if debug:
            print(f"Error in check_correctness: {e}")
        final_metadata = {
            "error": repr(e), 
            "error_code": -5, 
            "error_message": "Execution interrupted or crashed"
        }
    finally:
        # Ensure alarm is disabled
        signal.alarm(0)

    return final_res, final_metadata


def evaluate_generations_by_problem(args):
    problem_generations: list[str] = args[0]
    sample = args[1]
    debug: bool = args[2]
    timeout: int = args[3]

    res = []
    metadata = []
    for o_idx, o in enumerate(problem_generations):
        curr_res = [-2]
        try:
            curr_res, curr_metadata = check_correctness(
                sample, o, timeout=timeout, debug=debug
            )
            if debug:
                print(f"\nSuccessful compilation of task {o_idx}!")
            fixed = []
            for e in curr_res:
                if isinstance(e, np.ndarray):
                    e = e.item(0)
                if isinstance(e, np.bool_):
                    e = bool(e)
                fixed.append(e)
            curr_res = fixed
            if not np.all(curr_res):
                if debug:
                    print(f"Results were not True for all test cases {curr_res=}\n")
        except Exception as e:
            if debug:
                print(f"Compilation failed, test framework exception = {repr(e)}{e}\n")
            # break
            curr_metadata = {
                "error": repr(e),
                "error_code": -5,
                "error_message": "TestRunnerError",
            }
        finally:
            assert isinstance(curr_res, list), curr_res
            assert isinstance(curr_metadata, dict), curr_metadata
            res.append(curr_res)
            metadata.append(curr_metadata)
    if debug:
        for i, r in enumerate(problem_generations):
            print("Sample\n")
            print(r)
            print("\n")
            print("Result\n")
            print(res[i])
            print("*" * 30 + "\n\n")
    return res, metadata


def extract_code(model_output: str):
    outputlines = model_output.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    # Take the first block only. 
    # Many models output explanation in a second block or use multiple blocks.
    # The first block is usually the solution code.
    start_idx = indexlines[0]
    end_idx = indexlines[1]
    
    content = outputlines[start_idx + 1 : end_idx]
    if not content:
        return ""
    return "\n".join(content)


import multiprocessing.pool

# Enable nested multiprocessing by using non-daemonic processes
# class NoDaemonProcess(multiprocessing.Process):
#     @property
#     def daemon(self):
#         return False

#     @daemon.setter
#     def daemon(self, value):
#         pass

# class NoDaemonContext(type(multiprocessing.get_context())):
#     def Process(self, *args, **kwds):
#         proc = super().Process(*args, **kwds)
#         proc.__class__ = NoDaemonProcess
#         return proc

# We need to patch the pool creation or use a custom pool
# Since we use ctx.Pool, we can try to use a custom context or just use a workaround
# Simpler workaround: use concurrent.futures.ProcessPoolExecutor with a specific context? 
# No, ProcessPoolExecutor is also daemon.

# Let's just use a simple custom Pool implementation that uses NoDaemonProcess
# Or simpler: just use a loop of Processes if parallelism isn't strictly required at the top level?
# But we want parallelism.

# Reliable way to allow nested multiprocessing:
# Use 'spawn' (already done) AND use a custom pool class.

# class NoDaemonPool(multiprocessing.pool.Pool):
#     def Process(self, *args, **kwds):
#         proc = super().Process(*args, **kwds)
#         proc.__class__ = NoDaemonProcess
#         return proc
        
def evaluate_generations(
    samples_list: list,
    generations_list: list[list[str]],
    debug: bool = False,
    num_process_evaluate: int = 16,
    timeout=6,
):
    """We take the list of code generations and try to compile them
     and the run their corresponding unit tests which are retrieved from the APPS dataset.

    Args:
        generations: list of code generations (same order as samples in APPS dataset)
        level: difficulty level used in the generation, can be "all", "introductory", "interview" or "competition"

    Returns:
        results: dictionary of results, key is the problem index, value is a list of results for each generation
    """

    # generations are code generations in the same order of the dataset

    inputs = [
        [(generations_list[index], samples_list[index], debug, timeout), index]
        for index in range(len(generations_list))
    ]

    results = {}
    metadata = {}
    
    # Process in chunks to avoid resource exhaustion/zombies
    chunk_size = 50  # Increased chunk size since we removed inner process overhead
    
    with tqdm(total=len(inputs)) as pbar:
        for i in range(0, len(inputs), chunk_size):
            chunk_inputs = inputs[i : i + chunk_size]
            
            # Force GC
            gc.collect()
            
            # Use 'spawn' start method to ensure clean process state
            # This avoids inheriting file descriptors or locks from parent process
            # which can cause deadlocks or resource leaks
            ctx = multiprocessing.get_context("spawn")
            
            # Now that we removed the inner process, we can use a standard Pool
            # No need for NoDaemonPool anymore as we don't nest processes.
            
            with ctx.Pool(processes=1 if debug else num_process_evaluate) as pool:
                # Use apply_async to map tasks
                futures = {}
                for arg, index in chunk_inputs:
                    future = pool.apply_async(evaluate_generations_by_problem, (arg,))
                    futures[future] = index
                
                # Close pool and join to ensure resources are cleaned up
                pool.close()
                
                # Collect results
                for future, index in futures.items():
                    try:
                        # Add timeout to get() to prevent hanging indefinitely
                        results[index], metadata[index] = future.get(timeout=timeout * 100 + 60) 
                    except Exception as e:
                         # Log error but don't crash everything
                         print(f"Error processing task {index}: {e}")
                         results[index] = [] 
                         metadata[index] = {"error": str(e)}
                    pbar.update(1)
                
                pool.join()

    assert len(results) == len(
        inputs
    ), f"results = {len(results)} inputs = {len(inputs)} {results=}"
    # results = {i: r for r, (_, i) in zip(results, inputs)}

    return results, metadata


class Platform(Enum):
    LEETCODE = "leetcode"
    CODEFORCES = "codeforces"
    ATCODER = "atcoder"


class Difficulty(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class TestType(Enum):
    STDIN = "stdin"
    FUNCTIONAL = "functional"


@dataclass
class Test:
    input: str
    output: str
    testtype: TestType

    def __post_init__(self):
        self.testtype = TestType(self.testtype)
        # if self.testtype == TestType.FUNCTIONAL:
        #     self.input = json.loads(self.input)
        #     self.output = json.loads(self.output)


@dataclass
class CodeGenerationProblem:
    question_title: str
    question_content: str
    platform: Platform
    question_id: str
    contest_id: str
    contest_date: datetime
    starter_code: str
    difficulty: Difficulty
    public_test_cases: list[Test]
    private_test_cases: list[Test]
    metadata: dict

    def __post_init__(self):
        self.platform = Platform(self.platform)
        self.difficulty = Difficulty(self.difficulty)
        self.contest_date = datetime.fromisoformat(self.contest_date)

        self.public_test_cases = json.loads(self.public_test_cases)  # type: ignore
        self.public_test_cases = [Test(**t) for t in self.public_test_cases]

        try:
            self.private_test_cases = json.loads(self.private_test_cases)  # type: ignore
        except:
            self.private_test_cases = json.loads(
                pickle.loads(
                    zlib.decompress(
                        base64.b64decode(self.private_test_cases.encode("utf-8"))  # type: ignore
                    )
                )
            )  # type: ignore
        self.private_test_cases = [Test(**t) for t in self.private_test_cases]

        self.metadata = json.loads(self.metadata)  # type: ignore

    def insert_output(self, output_list: list[str], code_list: list[str]) -> dict:
        return {
            "question_title": self.question_title,
            "question_content": self.question_content,
            "platform": self.platform.value,
            "question_id": self.question_id,
            "contest_id": self.contest_id,
            "contest_date": self.contest_date.isoformat(),
            "starter_code": self.starter_code,
            "difficulty": self.difficulty.value,
            "output_list": output_list,
            "code_list": code_list,
        }

    def insert_output_evaluation(
        self,
        output_list: list[str],
        code_list: list[str],
        graded_list: list[bool],
        **kwargs,
    ) -> dict:
        output = self.insert_output(output_list, code_list)
        output["graded_list"] = graded_list
        output["pass@1"] = graded_list.count(True) / len(graded_list)
        for k, v in kwargs.items():
            output[k] = v
        return output

    def get_evaluation_sample(self):
        return {
            "input_output": json.dumps(
                {
                    "inputs": [
                        t.input
                        for t in self.public_test_cases + self.private_test_cases
                    ],
                    "outputs": [
                        t.output
                        for t in self.public_test_cases + self.private_test_cases
                    ],
                    "fn_name": self.metadata.get("func_name", None),
                }
            ),
        }
    


class PromptConstants:

    FORMATTING_MESSAGE_WITH_STARTER_CODE = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."

    FORMATTING_WITHOUT_STARTER_CODE = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."


def build_prompt(question: CodeGenerationProblem):
    
    prompt = "You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests. You will NOT return anything except for the program.\n\n"
    prompt += f"Question:\n{question.question_content}\n\n"
    if question.starter_code:
        prompt += f"{PromptConstants.FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{question.starter_code}\n```\n\n"
    else:
        prompt += f"{PromptConstants.FORMATTING_WITHOUT_STARTER_CODE}\n\n"
        prompt += f"```python\n# YOUR CODE HERE\n```\n\n"

    return prompt



def load_lcb_code_gen_data(config, release_version="release_latest"):
    from datasets import load_dataset
    dataset = load_dataset(config.lcb_code_gen_dataset_path, split="test", version_tag=release_version, trust_remote_code=True)
    dataset = [CodeGenerationProblem(**p) for p in dataset]  # type: ignore
    data = []
    for id, sample in enumerate(tqdm(dataset, desc="Loading LiveCodeBench Dataset")):

        data.append({
            "task": "lcb_code_gen",
            "id": sample.question_id,
            "category": sample.platform,
            "raw_text": build_prompt(sample),
            "ground_truth": sample.get_evaluation_sample(),
        })
    
    return data


def evaluate_lcb_code_gen(df, config):
    df = df.sort_values("id").reset_index(drop=True)
    ids = sorted(set(df["id"]))
    samples_list = []
    generations_list = []
    print('Evaluating LiveCodeBench Code Generation.')
    for idx in ids:
        tmp_df = df[df["id"]==idx]
        samples_list.append(tmp_df["ground_truth"].values[0])
        generations_list.append([extract_code(x) for x in list(tmp_df["response"])])
    results, metadatas = evaluate_generations(
        samples_list=samples_list,
        generations_list=generations_list,
        debug=False,
        num_process_evaluate=config.lcb_code_gen_workers, 
        timeout=config.lcb_code_gen_timeout,
        )
    flattened_results = [all(i is True for i in item) for sublist in results.values() for item in sublist]
    df["is_correct"] = flattened_results
    return df
