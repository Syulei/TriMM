import argparse
import os
import torch
from train import main as train_main  # 确保 train.py 里有一个 main() 入口函数
import subprocess

def parse_args():
    parser = argparse.ArgumentParser(description="Training Script")
    # parser.add_argument("-p", type=int, default=29501, help="Port number for distributed training")
    # parser.add_argument("-d", type=int, default=0, help="Device ID")
    # parser.add_argument("-n", type=str, default="MFDepth", help="Experiment name")
    # parser.add_argument("dataset_name", type=str, default="MFDepth")
    parser.add_argument("--continue-fpath", dest="continue_fpath", default="log_final/log_mfnet/log_MFDepth_sigma_tiny_cromb_conmb_cvssdecoder/checkpoint/epoch-3.pth")

    return parser

def main():
    parser = parse_args()
    # os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
    # torchrun_cmd = (
    #     f"torchrun --nproc_per_node=1 train.py -p {args.p} -d {args.d} -n {args.n}"
    # )
    # print(f"Executing command: {torchrun_cmd}")
    train_main(parser=parser)  # 调用 train.py 里的 main 训练函数



# def main():
#     # 直接运行命令行
#     command = [
#         "torchrun",
#         "--nproc_per_node=1",
#         "train.py",
#         "-p", "29501",
#         "-d", "0",
#         "-n", "MFDepth"
#         ""
#     ]
#     subprocess.run(command, env={"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"})


if __name__ == "__main__":
    main()
