"""
학습 실행 + 종료 후 요약 리포트 출력 (학습 스크립트는 수정하지 않는 '바깥 감싸개' 방식)

사용법 1) 학습을 실행하면서 측정  ( -- 뒤에는 기존 accelerate launch 뒤에 쓰던 내용을 그대로 붙인다 )
    python train_with_report.py -- .\\diffusers\\examples\\dreambooth\\train_dreambooth_lora_sdxl.py --output_dir="runs/e2_bg02" ...
    - 내부에서 `현재 파이썬 -m accelerate.commands.launch ...` 로 실행한다 (노트 6번 #12 문제 방지).
    - 학습 출력(진행바 등)은 평소와 똑같이 화면에 나온다.
    - 끝나면(정상 종료 / 에러 / Ctrl+C 모두) 요약을 화면에 출력하고 <output_dir>/train_report.txt 로 저장한다.
      (같은 이름의 파일이 이미 있으면 train_report_2.txt 처럼 새 이름으로 저장 -> 기존 파일을 덮어쓰지 않음)

사용법 2) 이미 끝난 학습 폴더를 로그로만 분석 (VRAM은 측정 불가, 화면 출력만 하고 파일은 만들지 않음)
    python train_with_report.py --from-run runs/e1_v2

측정 항목과 출처
    - 총 소요 시간        : 실행 시작 ~ 프로세스 종료 (파이썬 time 으로 직접 측정)
    - 모델 로딩 시간      : 실행 시작 ~ 첫 loss 기록 시각 (TensorBoard 로그의 시각)
    - 학습 루프 시간/스텝당 시간 : 첫 loss 기록 ~ 마지막 loss 기록 (TensorBoard 로그)
    - 체크포인트별 시간   : checkpoint-N 폴더가 만들어진 시각의 간격
    - loss               : TensorBoard 로그의 loss (스텝마다 출렁이므로 구간 평균도 함께 출력)
    - VRAM               : nvidia-smi 로 GPU 전체 사용량을 주기적으로 읽어 최대값 기록
                           (Windows 에서는 프로세스별 사용량이 [N/A] 로 나와서 GPU 전체 값을 쓴다.
                            그래서 다른 프로그램 사용분이 포함된다 -> 학습 전 사용량을 빼서 '증가분'도 함께 출력)
"""

import argparse
import glob
import os
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime


# ---------------------------------------------------------------- 작은 도우미 함수들

def fmt_dur(sec):
    """초 -> '1시간 02분 03초' 형태 문자열"""
    if sec is None:
        return "측정 불가"
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}시간 {m:02d}분 {s:02d}초" if h else f"{m}분 {s:02d}초"


def fmt_time(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "-"


def get_arg(args, name, default=None):
    """학습 인자 목록에서 '--name=값' 또는 '--name 값' 형태의 값을 찾는다."""
    for i, a in enumerate(args):
        if a.startswith(name + "="):
            return a.split("=", 1)[1].strip('"')
        if a == name and i + 1 < len(args):
            return args[i + 1].strip('"')
    return default


def created_time(path):
    """폴더/파일이 만들어진 시각 (Windows 는 st_birthtime 또는 st_ctime 이 생성 시각)"""
    st = os.stat(path)
    return getattr(st, "st_birthtime", st.st_ctime)


def read_gpu_mem(gpu):
    """nvidia-smi 로 (사용 MiB, 전체 MiB) 를 읽는다. 실패하면 None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        used, total = (int(x) for x in out.split(","))
        return used, total
    except Exception:
        return None


class VramMonitor(threading.Thread):
    """학습이 도는 동안 별도 스레드에서 몇 초마다 GPU 사용량을 읽어 최대값을 기억한다."""

    def __init__(self, gpu, interval):
        super().__init__(daemon=True)
        self.gpu, self.interval = gpu, interval
        self.peak, self.total, self.samples = None, None, []
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            r = read_gpu_mem(self.gpu)
            if r:
                used, self.total = r
                self.samples.append(used)
                self.peak = used if self.peak is None else max(self.peak, used)
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=15)


# ---------------------------------------------------------------- 로그/폴더 분석

def find_event_file(output_dir, after_ts=None):
    """output_dir/logs 아래의 TensorBoard 이벤트 파일 중 가장 최근 것 (after_ts 이후 것만)"""
    files = glob.glob(os.path.join(output_dir, "**", "events.out.tfevents.*"), recursive=True)
    if after_ts is not None:
        files = [f for f in files if os.path.getmtime(f) >= after_ts]
    return max(files, key=os.path.getmtime) if files else None


def read_loss(event_file):
    """loss 기록을 읽어 {step: [값...]}, 첫/마지막 기록 시각을 돌려준다.
    (이 학습 스크립트는 gradient accumulation 의 작은 스텝마다 같은 global step 으로 기록하므로
     step 하나에 값이 여러 개(=accum 4) 있다 -> step 별 평균을 쓴다)"""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None, "tensorboard 패키지가 없어 loss/스텝 시간을 읽지 못함"
    ea = EventAccumulator(event_file, size_guidance={"scalars": 0})  # 0 = 전부 읽기
    ea.Reload()
    if "loss" not in ea.Tags().get("scalars", []):
        return None, "로그에 loss 기록이 없음"
    ev = ea.Scalars("loss")
    by_step = {}
    for e in ev:
        by_step.setdefault(e.step, []).append(e.value)
    return {
        "by_step": {k: statistics.mean(v) for k, v in by_step.items()},
        "first_wall": ev[0].wall_time,
        "last_wall": ev[-1].wall_time,
        "first_step": ev[0].step,
        "last_step": ev[-1].step,
    }, None


def checkpoint_times(output_dir, after_ts=None):
    """[(스텝, 생성 시각)] 을 스텝 순서로. after_ts 가 있으면 이번 실행에서 만든 것만."""
    res = []
    for d in glob.glob(os.path.join(output_dir, "checkpoint-*")):
        try:
            step = int(os.path.basename(d).split("-")[1])
        except (IndexError, ValueError):
            continue
        t = created_time(d)
        if after_ts is None or t >= after_ts:
            res.append((step, t))
    return sorted(res)


# ---------------------------------------------------------------- 리포트 만들기

def build_report(output_dir, start_ts, end_ts, exit_code, interrupted, vram, cmd, ckpt_steps_arg):
    L = []
    add = L.append
    add("=" * 64)
    add(" 학습 요약 리포트")
    add("=" * 64)
    add(f"출력 폴더       : {output_dir}")
    if cmd:
        add(f"명령어          : {' '.join(cmd)}")
    add(f"시작 / 종료     : {fmt_time(start_ts)}  ->  {fmt_time(end_ts)}")

    # 종료 상태
    if interrupted:
        add("종료 상태       : 사용자가 중단함 (Ctrl+C)")
    elif exit_code is None:
        add("종료 상태       : 알 수 없음 (로그 분석 모드)")
    elif exit_code == 0:
        add("종료 상태       : 정상 종료 (exit code 0)")
    else:
        add(f"종료 상태       : 비정상 종료 (exit code {exit_code} = 0x{exit_code & 0xFFFFFFFF:08X})")

    # 시간
    add("")
    add("[시간]")
    total = (end_ts - start_ts) if (start_ts and end_ts) else None
    add(f"  총 소요 시간          : {fmt_dur(total)}")

    event_file = find_event_file(output_dir, after_ts=start_ts if cmd else None)
    loss, loss_err = (read_loss(event_file) if event_file else (None, "TensorBoard 로그 파일을 찾지 못함"))

    if loss:
        if start_ts and cmd:
            add(f"  모델 로딩 등 준비     : {fmt_dur(loss['first_wall'] - start_ts)}  (시작 ~ 첫 학습 스텝)")
        loop = loss["last_wall"] - loss["first_wall"]
        n = loss["last_step"] - loss["first_step"]
        add(f"  학습 루프             : {fmt_dur(loop)}  (step {loss['first_step']} ~ {loss['last_step']})")
        if n > 0:
            add(f"  스텝당 평균           : {loop / n:.2f}초")
        if end_ts and cmd:
            add(f"  마무리(LoRA 저장 등)  : {fmt_dur(end_ts - loss['last_wall'])}")
    else:
        add(f"  (스텝 시간: {loss_err})")

    # 체크포인트
    cks = checkpoint_times(output_dir, after_ts=start_ts if cmd else None)
    add("")
    add("[체크포인트]")
    if not cks:
        add("  이번 실행에서 만들어진 체크포인트 없음")
    else:
        prev_t = loss["first_wall"] if loss else None
        prev_step = loss["first_step"] if loss else None
        add("  체크포인트          생성 시각     이전 구간 소요    스텝당")
        for step, t in cks:
            if prev_t is not None:
                d = t - prev_t
                per = f"{d / (step - prev_step):.2f}초" if step > prev_step else "-"
                add(f"  checkpoint-{step:<6}  {datetime.fromtimestamp(t):%H:%M:%S}     {fmt_dur(d):>10}     {per}")
            else:
                add(f"  checkpoint-{step:<6}  {datetime.fromtimestamp(t):%H:%M:%S}")
            prev_t, prev_step = t, step
        if ckpt_steps_arg:
            add(f"  (checkpointing_steps = {ckpt_steps_arg}, 첫 구간은 첫 학습 스텝부터 잰 시간)")

    # loss
    add("")
    add("[loss]  (스텝마다 timestep/노이즈가 랜덤이라 크게 출렁임 -> 구간 평균을 함께 봄)")
    if loss:
        steps = sorted(loss["by_step"])
        vals = [loss["by_step"][s] for s in steps]
        k = min(50, len(vals))
        add(f"  마지막 스텝 loss      : {vals[-1]:.4f}  (step {steps[-1]})")
        add(f"  처음 {k}스텝 평균      : {statistics.mean(vals[:k]):.4f}")
        add(f"  마지막 {k}스텝 평균    : {statistics.mean(vals[-k:]):.4f}")
    else:
        add(f"  {loss_err}")

    # VRAM
    add("")
    add("[VRAM]  (nvidia-smi 의 GPU 전체 사용량, 다른 프로그램 사용분 포함)")
    if vram and vram.get("peak") is not None:
        add(f"  학습 전 사용량        : {vram['baseline']:,} MiB")
        add(f"  최대 사용량           : {vram['peak']:,} / {vram['total']:,} MiB")
        add(f"  학습으로 늘어난 최대치: 약 {vram['peak'] - vram['baseline']:,} MiB")
        add(f"  (측정 간격 {vram['interval']}초, 측정 {vram['n']}회 -> 아주 짧은 순간의 최대값은 놓칠 수 있음)")
    else:
        add("  측정 안 함 (로그 분석 모드이거나 nvidia-smi 실패)")

    if event_file:
        add("")
        add(f"참고한 로그 파일: {event_file}")
    add("=" * 64)
    return "\n".join(L)


def save_report(output_dir, text):
    """train_report.txt 가 이미 있으면 train_report_2.txt, _3 ... 으로 저장 (덮어쓰지 않음)"""
    if not os.path.isdir(output_dir):
        return None
    path = os.path.join(output_dir, "train_report.txt")
    i = 2
    while os.path.exists(path):
        path = os.path.join(output_dir, f"train_report_{i}.txt")
        i += 1
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return path


# ---------------------------------------------------------------- 메인

def main():
    # '--' 앞은 이 스크립트의 옵션, 뒤는 학습 스크립트 경로와 인자
    argv = sys.argv[1:]
    if "--" in argv:
        i = argv.index("--")
        own, train_args = argv[:i], argv[i + 1:]
    else:
        own, train_args = argv, []

    p = argparse.ArgumentParser(description="학습 실행 + 종료 후 요약 리포트")
    p.add_argument("--from-run", help="이미 끝난 학습 폴더를 로그로만 분석 (예: runs/e1_v2)")
    p.add_argument("--gpu", type=int, default=0, help="VRAM 을 읽을 GPU 번호 (기본 0)")
    p.add_argument("--poll", type=float, default=2.0, help="VRAM 측정 간격(초), 기본 2")
    opt = p.parse_args(own)

    # ---- 모드 2: 로그 분석만
    if opt.from_run:
        if not os.path.isdir(opt.from_run):
            sys.exit(f"폴더가 없음: {opt.from_run}")
        print(build_report(opt.from_run, None, None, None, False, None, None, None))
        return

    # ---- 모드 1: 학습 실행
    if not train_args:
        p.print_help()
        sys.exit("\n예: python train_with_report.py -- .\\diffusers\\examples\\dreambooth\\train_dreambooth_lora_sdxl.py --output_dir=runs/xxx ...")

    output_dir = get_arg(train_args, "--output_dir")
    if not output_dir:
        sys.exit("학습 인자에 --output_dir 이 없음")
    if os.path.isdir(output_dir) and glob.glob(os.path.join(output_dir, "checkpoint-*")):
        # 기존 결과를 덮어쓰지 않기 위한 안전장치
        sys.exit(f"[중단] {output_dir} 에 이미 체크포인트가 있음. 기존 결과를 지키기 위해 새 폴더 이름을 쓰세요.")

    cmd = [sys.executable, "-m", "accelerate.commands.launch"] + train_args
    print(f"[train_with_report] 실행 파이썬: {sys.executable}")
    print(f"[train_with_report] 출력 폴더  : {output_dir}")

    base = read_gpu_mem(opt.gpu)
    mon = VramMonitor(opt.gpu, opt.poll)

    start_ts = time.time()
    mon.start()
    interrupted = False
    proc = subprocess.Popen(cmd)
    try:
        exit_code = proc.wait()
    except KeyboardInterrupt:
        # Ctrl+C 는 학습 프로세스에도 같이 전달된다. 끝날 때까지 기다린 뒤 리포트를 낸다.
        interrupted = True
        try:
            exit_code = proc.wait(timeout=60)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            proc.kill()
            exit_code = proc.wait()
    end_ts = time.time()
    mon.stop()

    vram = None
    if base and mon.peak is not None:
        vram = {"baseline": base[0], "peak": mon.peak, "total": mon.total,
                "interval": opt.poll, "n": len(mon.samples)}

    report = build_report(output_dir, start_ts, end_ts, exit_code, interrupted, vram, cmd,
                          get_arg(train_args, "--checkpointing_steps"))
    print("\n" + report)
    saved = save_report(output_dir, report)
    if saved:
        print(f"[train_with_report] 리포트 저장: {saved}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
