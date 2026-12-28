"""Launch E, C, D in order after sustained GPU admission thresholds.

Each experiment keeps its GPU through train50/test50/resume100/test100.
Separate qualifying GPUs may run concurrently; start order is always E,C,D.
No existing GPU process is stopped or altered.
"""
import argparse
import csv
import fcntl
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VARIANTS = ['E', 'C', 'D']
EXPERIMENTS = {
    'E': 'brics_s0_hybrid_experts_e_deep_scorer',
    'C': 'brics_s0_hybrid_experts_c_no_global',
    'D': 'brics_s0_hybrid_experts_d_no_experts_no_global',
}


def parse_gpu_rows(output):
    result = []
    for row in csv.reader(output.splitlines()):
        if len(row) != 3:
            continue
        try:
            index, free, utilization = map(int, row)
        except ValueError:
            continue
        if 0 <= index <= 7 and free >= 0 and 0 <= utilization <= 100:
            result.append((index, free, utilization))
    return result


def update_streaks(rows, streaks, reserved, min_free, max_util):
    eligible = []
    observed = set()
    for index, free, utilization in rows:
        observed.add(index)
        if index not in reserved and free >= min_free and utilization <= max_util:
            streaks[index] += 1
            eligible.append((index, free, utilization))
        else:
            streaks[index] = 0
    for index in set(streaks) - observed:
        streaks[index] = 0
    return sorted(eligible, key=lambda row: (-row[1], row[2], row[0]))


def session_alive(name):
    return subprocess.run(['tmux', 'has-session', '-t', name], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def save_state(path, state):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2))
    os.replace(str(temporary), str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--min-free-mib', type=int, default=28000)
    parser.add_argument('--max-util', type=int, default=40)
    parser.add_argument('--stable-samples', type=int, default=3)
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    if args.stable_samples < 1 or args.interval <= 0 or args.min_free_mib < 0 or not 0 <= args.max_util <= 100:
        parser.error('invalid admission thresholds')
    folder = REPO / 'work_dirs' / 'expert_capacity_global_queue'
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'scheduler.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Scheduler already running')
    state_path = folder / 'state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'submitted': {}}
    state['criteria'] = vars(args)
    state['launch_order'] = VARIANTS
    save_state(state_path, state)
    streaks = defaultdict(int)
    def log(message):
        print('[{}] {}'.format(time.strftime('%F %T'), message), flush=True)
    log('Queue E -> C -> D; free >= {}MiB, GPU utilization <= {}%, {} consecutive samples, {}s interval'.format(
        args.min_free_mib, args.max_util, args.stable_samples, args.interval))
    last_report = 0
    while True:
        remaining = [v for v in VARIANTS if v not in state['submitted']]
        if not remaining:
            log('All three experiments submitted; their independent tmux sessions continue training/evaluation.')
            return
        reserved = {entry['gpu'] for entry in state['submitted'].values() if session_alive(entry['session'])}
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                     '--format=csv,noheader,nounits'], check=True, text=True, capture_output=True)
            rows = parse_gpu_rows(result.stdout)
            if not rows:
                raise ValueError('No valid GPU statistics returned')
        except (subprocess.CalledProcessError, OSError, ValueError) as error:
            streaks.clear()
            log('GPU query failed; no launch: {}'.format(error))
            time.sleep(args.interval)
            continue
        eligible = update_streaks(rows, streaks, reserved, args.min_free_mib, args.max_util)
        if time.monotonic() - last_report >= 30:
            log('Pending={} reserved={} GPU(index,freeMiB,util%)={}'.format(remaining, sorted(reserved), rows))
            last_report = time.monotonic()
        for gpu, free, utilization in eligible:
            if streaks[gpu] < args.stable_samples or not remaining:
                continue
            variant = remaining[0]
            experiment = EXPERIMENTS[variant]
            session = 'brics_expert_{}_gpu{}'.format(variant.lower(), gpu)
            checkpoint = REPO / 'work_dirs' / experiment / 'checkpoints' / 'last_seed42.pth'
            if checkpoint.exists() or session_alive(session):
                raise SystemExit('Refusing duplicate run for {}: existing checkpoint/session'.format(variant))
            # Recheck immediately before launch, since other jobs may have arrived.
            try:
                current = subprocess.run(['nvidia-smi', '--id={}'.format(gpu),
                                          '--query-gpu=index,memory.free,utilization.gpu',
                                          '--format=csv,noheader,nounits'], check=True, text=True, capture_output=True)
            except (subprocess.CalledProcessError, OSError) as error:
                streaks[gpu] = 0
                log('Prelaunch GPU query failed; retry later: {}'.format(error))
                continue
            fresh = parse_gpu_rows(current.stdout)
            if not fresh or fresh[0][1] < args.min_free_mib or fresh[0][2] > args.max_util:
                streaks[gpu] = 0
                continue
            command = 'bash {} {} {}'.format(REPO / 'tools/run_brics_s0_expert_capacity_global_50_100.sh', variant, gpu)
            subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(REPO), command], check=True)
            state['submitted'][variant] = {'gpu': gpu, 'session': session, 'experiment': experiment,
                                           'time': time.strftime('%F %T'), 'free_mib_at_launch': fresh[0][1],
                                           'utilization_at_launch': fresh[0][2]}
            save_state(state_path, state)
            reserved.add(gpu)
            streaks[gpu] = 0
            remaining.pop(0)
            log('LAUNCHED {} on GPU{}: {} free MiB, {}% utilization, session={}'.format(
                variant, gpu, fresh[0][1], fresh[0][2], session))
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
