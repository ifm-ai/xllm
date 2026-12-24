#!/usr/bin/env bash
# Pre-PR test run: unit tests (pytest, 1 GPU) + multi-GPU torchrun tests on one 8-GPU node.
# Run it on your branch before opening / updating a PR and paste the SUMMARY block into the PR.
#
#   conda activate <your xllm env>         # the job uses the env active at submit time (sbatch exports it)
#   cd <your xllm checkout>
#   sbatch tests/runner/run_tests.sbatch
#   STEPS="pytest muon" sbatch tests/runner/run_tests.sbatch    # only some steps (names: see STEP list below)
#
# Log: xllm-tests-<job>.log in the directory you submit from (gitignored by *.log);
# per-step logs: slurm_logs/tests/<job>/.
# The code under test is the checkout you submit from (uncommitted changes included). Compiled ops
# (xllm_extension, xattn) come from your env: if you change csrc/, rebuild them first.
#SBATCH --job-name=xllm-tests
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --partition=main
#SBATCH --time=01:00:00
#SBATCH --output=xllm-tests-%j.log

set -uo pipefail

# SLURMD_NODENAME is set only in a job running on a compute node (not with plain bash, nor in an salloc shell,
# which stays on the login node here)
if [ -z "${SLURMD_NODENAME:-}" ]; then
    echo "not inside a Slurm job on a compute node; submit with: sbatch $0"
    exit 1
fi

# --- environment ---------------------------------------------------------------------------------
REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$(git -C "$REPO" rev-parse --show-toplevel)" || exit 1
export PYTHONPATH=$PWD                 # import this checkout's xllm and tests, not an editable install elsewhere
export ENABLE_FLASH_ATTENTION_3=${ENABLE_FLASH_ATTENTION_3:-True}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
TORCH_LIB=$(python -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))') \
    || { echo "python $(command -v python) cannot import torch: activate your xllm env before submitting"; exit 1; }
export LD_LIBRARY_PATH=$TORCH_LIB:${LD_LIBRARY_PATH:-}
NGPU=$(python -c 'import torch; print(torch.cuda.device_count())')
[ "$NGPU" -ge 8 ] || { echo "need 8 GPUs, this job sees $NGPU on $(hostname -s)"; exit 1; }

LOG_DIR=$PWD/slurm_logs/tests/${SLURM_JOB_ID}
mkdir -p "$LOG_DIR"
STEP_TIMEOUT=${STEP_TIMEOUT:-20m}      # a hung NCCL step fails instead of eating the whole allocation

# pytest: skip benchmarks, script-style files and the tests already failing on main (see the two lists)
PYTEST_ARGS=(--ignore-glob='*_speed.py')
while read -r f; do PYTEST_ARGS+=(--ignore="$f"); done < <(grep -v -e '^#' -e '^\s*$' tests/runner/pytest_ignore.txt)
DESELECT=()
while read -r t; do DESELECT+=(--deselect="$t"); done < <(grep -v -e '^#' -e '^\s*$' tests/runner/known_failures.txt)
PYTEST_ARGS+=("${DESELECT[@]}")
DESELECT_STR=$(printf '%q ' "${DESELECT[@]}")

# Steps already failing on main: they still run and are reported as KNOWN_FAIL, but don't fail OVERALL.
# (none right now; add a step name here when main breaks it and nobody can fix it at once)
KNOWN_BROKEN_STEPS=${KNOWN_BROKEN_STEPS:-""}

TR="torchrun --standalone"
# --- steps: name | command -----------------------------------------------------------------------
STEP=(
    "pytest|CUDA_VISIBLE_DEVICES=0 python -m pytest tests $(printf '%q ' "${PYTEST_ARGS[@]}")-q -rfEs -p no:cacheprovider"
    "stream_eps_tp2|$TR --nproc_per_node=2 -m pytest -q -p no:cacheprovider tests/test_stream_norm_eps.py $DESELECT_STR"
    "stream_eps_cp2|STREAM_EPS_PARALLEL=cp $TR --nproc_per_node=2 -m pytest -q -p no:cacheprovider tests/test_stream_norm_eps.py $DESELECT_STR"
    "ihc_parallel|$TR --nproc_per_node=4 -m pytest -q -p no:cacheprovider tests/test_ihc_parallel.py"
    "all2all|$TR --nproc_per_node=8 tests/test_all2all.py"
    "dcp|$TR --nproc_per_node=8 tests/test_dcp.py"
    "muon|$TR --nproc_per_node=8 tests/test_muon.py"
    "muon_moe_tp1|$TR --nproc_per_node=8 tests/test_muon_moe.py"
    "muon_moe_tp2|TP=2 $TR --nproc_per_node=8 tests/test_muon_moe.py"
    "aux_loss_tp|$TR --nproc_per_node 8 tests/moe/test_aux_loss_tp.py"
    "data_loader|$TR --nproc_per_node=2 tests/data/test_data_loader.py"   # needs TOKENIZER_PATH + data
)
STEPS=${STEPS:-$(printf '%s\n' "${STEP[@]}" | cut -d'|' -f1 | tr '\n' ' ')}

echo "=== $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD) | $(hostname) | python $(command -v python)"
git status --short | sed 's/^/    dirty: /'
nvidia-smi -L

declare -a SUMMARY
status=0
for entry in "${STEP[@]}"; do
    name=${entry%%|*}; cmd=${entry#*|}
    [[ " $STEPS " == *" $name "* ]] || continue
    if [ "$name" = data_loader ] && [ ! -e "${TOKENIZER_PATH:-/nonexistent}" ]; then
        SUMMARY+=("$(printf '%-16s %-10s %6s  %s' "$name" SKIP - 'set TOKENIZER_PATH (and DATA / DATA_FILE) to run')")
        continue
    fi
    log=$LOG_DIR/$name.log
    echo; echo "=================== [$name] $cmd"
    t0=$SECONDS
    timeout "$STEP_TIMEOUT" bash -c "$cmd" > "$log" 2>&1
    rc=$?; dt=$((SECONDS - t0))
    if [ $rc -eq 0 ]; then res=PASS; else res=FAIL; fi
    [ $rc -eq 124 ] && res=TIMEOUT
    if [[ " $KNOWN_BROKEN_STEPS " == *" $name "* ]]; then
        [ $res = PASS ] && res="PASS(fixed? remove from KNOWN_BROKEN_STEPS)" || res=KNOWN_FAIL
    elif [ $res != PASS ]; then
        status=1
    fi
    # last pytest summary line, if any
    note=$(grep -E '^=*.* (passed|failed|error).* in [0-9.]+s' "$log" | tail -1 | sed 's/=//g; s/^ *//')
    SUMMARY+=("$(printf '%-16s %-10s %5ss  %s' "$name" "$res" "$dt" "$note")")
    echo "[$name] $res in ${dt}s, log: $log"
    if [[ $res != PASS* ]]; then   # show the first traceback (rank 0 first) and the tail
        grep -v '^\[rank[1-9]' "$log" | grep -B2 -A30 -m1 'Traceback' | head -50
        echo "--- tail:"; tail -20 "$log"
    fi
done

echo
echo "=================== SUMMARY ($(git rev-parse --short HEAD)$( [ -n "$(git status --porcelain)" ] && echo ' + uncommitted changes'), job $SLURM_JOB_ID)"
printf '%s\n' "${SUMMARY[@]}"
echo "OVERALL: $( [ $status -eq 0 ] && echo PASS || echo FAIL )   per-step logs: $LOG_DIR"
exit $status
