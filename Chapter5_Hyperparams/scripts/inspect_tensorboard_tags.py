# 对应文档: §5.4 实验跟踪工具 - TensorBoard 实际指标体检脚本
"""读取一个已有 TensorBoard event 文件，列出当前 runner 真正记录的标量标签。

用法：
  python -u scripts/inspect_tensorboard_tags.py --log_dir ..\\Chapter3_TienKungLab\\logs\\walk\\<run>
"""

import argparse
import pathlib
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

parser = argparse.ArgumentParser(description="§5.4 TensorBoard 标签体检脚本")
parser.add_argument("--log_dir", required=True, help="一个训练 run 的日志目录。")
parser.add_argument("--max_scalars", type=int, default=3, help="每个标签显示最近多少个标量点。")
args = parser.parse_args()


def main():
    log_dir = pathlib.Path(args.log_dir).resolve()
    events = sorted(log_dir.glob("events.out.tfevents.*"))
    if not events:
        raise SystemExit(f"未在 {log_dir} 找到 events.out.tfevents.*")

    accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    print("=" * 78)
    print("§5.4 TensorBoard 标签体检报告")
    print(f"日志目录：{log_dir}")
    print(f"event 文件：{len(events)} 个；标量标签：{len(tags)} 个")
    print("=" * 78)
    for tag in tags:
        points = accumulator.Scalars(tag)
        tail = points[-args.max_scalars :]
        preview = ", ".join(f"step={p.step}: {p.value:.6g}" for p in tail)
        print(f"  {tag:<36} {preview}")

    reward_terms = [tag for tag in tags if tag.startswith("Episode_Reward/")]
    print("\n结论：")
    if reward_terms:
        print(f"  检测到 {len(reward_terms)} 个逐项奖励标签。")
    else:
        print("  当前 run 未检测到 Episode_Reward/<term> 形式的逐项奖励标签。")
        print("  因而该版本只能直接观察训练回报、损失、策略噪声和性能；")
        print("  若需逐项奖励曲线，应在环境/runner 中额外写入这些标量。")


if __name__ == "__main__":
    main()
