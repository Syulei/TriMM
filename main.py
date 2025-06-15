import argparse
import os
import torch
from train import main as train_main  # 确保 train.py 里有一个 main() 入口函数
import subprocess
from predict_demo import run_demo

def parse_args():
    parser = argparse.ArgumentParser(description="Training Script")
    # parser.add_argument("-p", type=int, default=29501, help="Port number for distributed training")
    # parser.add_argument("-d", default="0, 1", help="Device ID")
    # parser.add_argument("-n", type=str, default="MFDepth", help="Experiment name")
    parser.add_argument("--continue-fpath", dest="continue_fpath", default="")
    parser.add_argument("--distributed", dest="distributed", default=False)
    parser.add_argument("--master_port", dest="master_port", default=29502)
    parser.add_argument("--nproc_per_node", dest="nproc_per_node", default=2)
    parser.add_argument("--local_rank", default=0, help="Local rank. Provided by torchrun")
    parser.add_argument("--dataset_name", dest="dataset_name", default="MFDepth")
    parser.add_argument("--predict_demo", dest="predict_demo", default=False)
    parser.add_argument("--checkpoint_predict", dest="checkpoint_predict", default="log_final/log_mfnet/log_MFDepth_sigma_tiny_cromb_conmb_cvssdecoder/checkpoint/epoch-119.pth")
    return parser

def main():
    parser = parse_args()
    # args = parser.parse_args()
    # os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1"
    # torchrun_cmd = (
    #     f"torchrun --nproc_per_node=1 train.py -p {args.p} -d {args.d} -n {args.n}"
    # )
    # print(f"Executing command: {torchrun_cmd}")
    args = parser.parse_args()
    if args.predict_demo == True:
        run_demo(parser=parser)
        return
    train_main(parser=parser)  # 调用 train.py 里的 main 训练函数


# def run_demo():
#     parser = argparse.ArgumentParser(description="Predict Demo")
#     parser.add_argument("--checkpoint_path", type=str, default="")
#     parser.add_argument("--dataset_name", dest="dataset_name", default="MFDepth")
#     run_demo(parser=parser)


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
