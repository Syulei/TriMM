import os.path as osp
import os
import sys
import time
import argparse
from datetime import datetime
import numpy as np
from matplotlib.rcsetup import validate_dashlist
from sklearn.metrics import confusion_matrix, label_ranking_loss
from utils.compute_score_testing import compute_results


from tqdm import tqdm

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from torch.nn.parallel import DistributedDataParallel

from dataloader.dataloader import get_train_loader
from models.builder import EncoderDecoder as segmodel
from dataloader.RGBXDataset import RGBXDataset, MFDepthDataset, KPDepthDataset, FMBDepthDataset
from dataloader.RGBXMultiScaleFilter import MFDepthMultiScaleFilter
from dataloader.dataloader import ValPre
from utils.init_func import init_weight, group_weight
from utils.lr_policy import WarmUpPolyLR
from engine.engine import Engine
from engine.logger import get_logger
from utils.pyt_utils import all_reduce_tensor
from utils.pyt_utils import ensure_dir, link_file, load_model, parse_devices
from utils.visualize import print_iou, show_img
from engine.logger import get_logger
from utils.metric import hist_info, compute_score
from eval import SegEvaluator
import shutil

from tensorboardX import SummaryWriter


def train(parser):
    # parser = argparse.ArgumentParser()
    logger = get_logger()

    os.environ['MASTER_PORT'] = '16005'

    with Engine(custom_parser=parser) as engine:
        args = parser.parse_args()
        print(args)

        dataset_name = args.dataset_name
        if dataset_name == 'mfnet':
            from configs.config_MFNet import config
        elif dataset_name == 'pst':
            from configs.config_pst900 import config
        elif dataset_name == 'nyu':
            from configs.config_nyu import config
        elif dataset_name == 'sun':
            from configs.config_sunrgbd import config
        elif dataset_name == 'MFDepth':
            from configs.config_MFDepth import config
        elif dataset_name == 'KPDepth':
            from configs.config_KPDepth import config
        elif dataset_name == 'FMBDepth':
            from configs.config_FMBDepth import config
        else:
            raise ValueError('Not a valid dataset name')

        print("=======================================")
        print(config.tb_dir)
        print("=======================================")

        cudnn.benchmark = True
        seed = config.seed
        if engine.distributed:
            seed = engine.local_rank
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        # data loader
        if dataset_name == 'MFDepth':
            # train_loader, train_sampler = get_train_loader(engine, MFDepthDataset, config)
            train_loader, train_sampler = get_train_loader(engine, MFDepthMultiScaleFilter, config)
            label_list = ['unlabeled', 'car', 'person', 'bike', 'curve', 'car stop', 'guardrail', 'color cone', 'bump']
            class_index = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        elif dataset_name == 'KPDepth':
            train_loader, train_sampler = get_train_loader(engine, KPDepthDataset, config)
            label_list = []
            class_index = []
        elif dataset_name == 'FMBDepth':
            train_loader, train_sampler = get_train_loader(engine, FMBDepthDataset, config)
            label_list = []
            class_index = []
        else:
            train_loader, train_sampler = get_train_loader(engine, RGBXDataset, config)

        if (engine.distributed and (engine.local_rank == 0)) or (not engine.distributed):
            tb_dir = config.tb_dir + '/{}'.format(time.strftime("%b%d_%d-%H-%M", time.localtime()))
            generate_tb_dir = config.tb_dir + '/tb'
            tb = SummaryWriter(log_dir=tb_dir)
            engine.link_tb(tb_dir, generate_tb_dir)

        # config network and criterion
        criterion = nn.CrossEntropyLoss(reduction='mean', ignore_index=config.background)

        if engine.distributed:
            BatchNorm2d = nn.SyncBatchNorm
        else:
            BatchNorm2d = nn.BatchNorm2d

        model = segmodel(cfg=config, criterion=criterion, norm_layer=BatchNorm2d)

        # group weight and config optimizer
        base_lr = config.lr
        if engine.distributed:
            base_lr = config.lr

        params_list = []
        params_list = group_weight(params_list, model, BatchNorm2d, base_lr)

        if config.optimizer == 'AdamW':
            optimizer = torch.optim.AdamW(params_list, lr=base_lr, betas=(0.9, 0.999), weight_decay=config.weight_decay)
        elif config.optimizer == 'SGDM':
            optimizer = torch.optim.SGD(params_list, lr=base_lr, momentum=config.momentum,
                                        weight_decay=config.weight_decay)
        else:
            raise NotImplementedError

        # config lr policy
        total_iteration = config.nepochs * config.niters_per_epoch
        lr_policy = WarmUpPolyLR(base_lr, config.lr_power, total_iteration,
                                 config.niters_per_epoch * config.warm_up_epoch)

        if engine.distributed:
            logger.info('.............distributed training.............')
            if torch.cuda.is_available():
                model.cuda()
                model = DistributedDataParallel(model, device_ids=[engine.local_rank],
                                                output_device=engine.local_rank, find_unused_parameters=False)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)

        engine.register_state(dataloader=train_loader, model=model,
                              optimizer=optimizer)
        if engine.continue_state_object:
            engine.restore_checkpoint()

        optimizer.zero_grad()
        model.train()
        logger.info('begin trainning:')

        # Initialize the evaluation dataset and evaluator
        val_setting = {'rgb_root': config.rgb_root_folder,
                       'rgb_format': config.rgb_format,
                       'gt_root': config.gt_root_folder,
                       'gt_format': config.gt_format,
                       'transform_gt': config.gt_transform,
                       'x_root': config.x_root_folder,
                       'x_format': config.x_format,
                       'x_single_channel': config.x_is_single_channel,
                       'depth_root': config.depth_root_folder,
                       'depth_format': config.depth_format,
                       'depth_single_channel': config.depth_is_single_channel,
                       'class_names': config.class_names,
                       'train_source': config.train_source,
                       'eval_source': config.eval_source,
                       'test_source': config.test_source,
                       'class_names': config.class_names}
        val_pre = ValPre(config=config, norm_mean=config.norm_mean, norm_std=config.norm_std)
        # val_dataset = MFDepthDataset(val_setting, 'val', val_pre)
        if dataset_name == 'MFDepth':
            # val_dataset = MFDepthDataset(val_setting, 'val', val_pre)
            # test_dataset = MFDepthDataset(val_setting, 'test', val_pre)
            val_dataset = MFDepthMultiScaleFilter(val_setting, 'val', val_pre)
            test_dataset = MFDepthMultiScaleFilter(val_setting, 'test', val_pre)
        elif dataset_name == 'KPDepth':
            val_dataset = KPDepthDataset(val_setting, 'val', val_pre)
            test_dataset = KPDepthDataset(val_setting, 'test', val_pre)
        elif dataset_name == 'FMBDepth':
            val_dataset = FMBDepthDataset(val_setting, 'val', val_pre)
            test_dataset = FMBDepthDataset(val_setting, 'test', val_pre)

        best_mean_iou = 0.0  # Track the best mean IoU for model saving
        best_epoch = 100000  # Track the epoch with the best mean IoU for model saving

        start_datetime = datetime.now().replace(microsecond=0)

        for epoch in range(engine.state.epoch, config.nepochs + 1):
            if engine.distributed:
                train_sampler.set_epoch(epoch)
            bar_format = '{desc}[{elapsed}<{remaining},{rate_fmt}]'
            pbar = tqdm(range(config.niters_per_epoch), file=sys.stdout,
                        bar_format=bar_format)
            dataloader = iter(train_loader)

            sum_loss = 0

            for idx in pbar:
                engine.update_iteration(epoch, idx)

                minibatch = next(dataloader)
                imgs = minibatch['data']
                gts = minibatch['label']
                modal_xs = minibatch['modal_x']
                depth = minibatch['depth']

                imgs = imgs.cuda(non_blocking=True)
                gts = gts.cuda(non_blocking=True)
                modal_xs = modal_xs.cuda(non_blocking=True)
                depth = depth.cuda(non_blocking=True)

                aux_rate = 0.2
                loss, out = model(imgs, modal_xs, depth, gts)  ######Loss change!============================================

                # reduce the whole loss over multi-gpu
                if engine.distributed:
                    reduce_loss = all_reduce_tensor(loss, world_size=engine.world_size)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                current_idx = (epoch - 1) * config.niters_per_epoch + idx
                lr = lr_policy.get_lr(current_idx)

                for i in range(len(optimizer.param_groups)):
                    optimizer.param_groups[i]['lr'] = lr

                if engine.distributed:
                    if dist.get_rank() == 0:
                        sum_loss += reduce_loss.item()
                        print_str = 'Epoch {}/{}'.format(epoch, config.nepochs) \
                                    + ' Iter {}/{}:'.format(idx + 1, config.niters_per_epoch) \
                                    + ' lr=%.4e' % lr \
                                    + ' loss=%.4f total_loss=%.4f' % (reduce_loss.item(), (sum_loss / (idx + 1)))
                        pbar.set_description(print_str, refresh=False)
                else:
                    sum_loss += loss
                    print_str = 'Epoch {}/{}'.format(epoch, config.nepochs) \
                                + ' Iter {}/{}:'.format(idx + 1, config.niters_per_epoch) \
                                + ' lr=%.4e' % lr \
                                + ' loss=%.4f total_loss=%.4f' % (loss, (sum_loss / (idx + 1)))
                    pbar.set_description(print_str, refresh=False)
                del loss

            if (engine.distributed and (engine.local_rank == 0)) or (not engine.distributed):
                tb.add_scalar('train_loss', sum_loss / len(pbar), epoch)

            if (epoch >= config.checkpoint_start_epoch) and (epoch % config.checkpoint_step == 0) or (
                    epoch == config.nepochs):
                if engine.distributed and (engine.local_rank == 0):
                    engine.save_and_link_checkpoint(config.checkpoint_dir,
                                                    config.log_dir,
                                                    config.log_dir_link)
                elif not engine.distributed:
                    engine.save_and_link_checkpoint(config.checkpoint_dir,
                                                    config.log_dir,
                                                    config.log_dir_link)

            # devices_val = [engine.local_rank] if engine.distributed else [0]
            torch.cuda.empty_cache()
            if engine.distributed:
                if dist.get_rank() == 0:
                    # only test on rank 0, otherwise there would be some synchronization problems
                    # evaluation to decide whether to save the model
                    if (epoch >= config.checkpoint_start_epoch) :
                        model.eval()
                        with torch.no_grad():
                            all_dev = parse_devices(args.devices)
                            # network = segmodel(cfg=config, criterion=None, norm_layer=nn.BatchNorm2d).cuda(all_dev[0])
                            # segmentor = SegEvaluator(dataset=val_dataset, class_num=config.num_classes,
                            #                          norm_mean=config.norm_mean, norm_std=config.norm_std,
                            #                          network=model, multi_scales=config.eval_scale_array,
                            #                          is_flip=config.eval_flip, devices=[model.device],
                            #                          verbose=False, config=config,
                            #                          )
                            # _, mean_IoU = segmentor.run(config.checkpoint_dir, str(epoch), config.val_log_file,
                            #                             config.link_val_log_file)

                            mean_IoU = validation(val_dataset=val_dataset, model=model, config=config,
                                                  epoch=epoch, args=args, start_datetime=start_datetime)

                            print('mean_IoU:', mean_IoU)

                            # Determine if the model performance improved
                            if mean_IoU > best_mean_iou:
                                # If the model improves, remove the saved best checkpoint for this epoch
                                checkpoint_path = os.path.join(config.checkpoint_dir, f'epoch-{best_epoch}.pth')
                                if os.path.exists(checkpoint_path):
                                    os.remove(checkpoint_path)
                                best_epoch = epoch
                                best_mean_iou = mean_IoU
                            else:
                                # If the model does not improve, remove the saved checkpoint for this epoch
                                checkpoint_path = os.path.join(config.checkpoint_dir, f'epoch-{epoch}.pth')
                                if os.path.exists(checkpoint_path):
                                    os.remove(checkpoint_path)

                        model.train()
            else:
                if (epoch >= config.checkpoint_start_epoch) :
                    model.eval()
                    with torch.no_grad():
                        # devices_val = [engine.local_rank] if engine.distributed else [0]
                        # segmentor = SegEvaluator(dataset=val_dataset, class_num=config.num_classes,
                        #                          norm_mean=config.norm_mean, norm_std=config.norm_std,
                        #                          network=model, multi_scales=config.eval_scale_array,
                        #                          is_flip=config.eval_flip, devices=[0],
                        #                          verbose=False, config=config,
                        #                          )
                        # _, mean_IoU = segmentor.run(config.checkpoint_dir, str(epoch), config.val_log_file,
                        #                             config.link_val_log_file)

                        mean_IoU = validation(val_dataset=val_dataset,model=model, config=config,
                                              epoch=epoch, args=args, start_datetime=start_datetime)


                        print('mean_IoU:', mean_IoU)

                        # Determine if the model performance improved
                        if mean_IoU > best_mean_iou:
                            # If the model improves, remove the saved checkpoint for this epoch
                            checkpoint_path = os.path.join(config.checkpoint_dir, f'epoch-{best_epoch}.pth')
                            if os.path.exists(checkpoint_path):
                                os.remove(checkpoint_path)
                            best_epoch = epoch
                            best_mean_iou = mean_IoU
                        else:
                            # If the model does not improve, remove the saved checkpoint for this epoch
                            checkpoint_path = os.path.join(config.checkpoint_dir, f'epoch-{epoch}.pth')
                            if os.path.exists(checkpoint_path):
                                os.remove(checkpoint_path)
                    model.train()


                       # 仅在满足 checkpoint 评估条件时进行测试（仅在主进程执行）
            if ((engine.distributed and dist.get_rank() == 0) or (not engine.distributed)) and \
               ((epoch >= config.checkpoint_start_epoch) ):
                # 构造测试数据集及 DataLoader（假设测试数据设置与验证类似，此处 mode 设为 'test'）
                # test_dataset = MFDepthDataset(val_setting, 'test', val_pre)
                test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config.batch_size,
                                                          shuffle=False, num_workers=4)
                model.eval()
                conf_total = np.zeros((config.num_classes, config.num_classes))
                label_list = ['unlabeled', 'car', 'person', 'bike', 'curve', 'car stop', 'guardrail', 'color cone', 'bump']
                # 使用 config.checkpoint_dir 作为保存结果的目录
                testing_results_file = os.path.join(config.checkpoint_dir, 'testing_results_file.txt')

                test_batch = iter(test_loader)
                it = 0
                with torch.no_grad():
                    for i in range(len(test_loader)):
                        minibatch = next(test_batch)
                        imgs = minibatch['data']
                        gts = minibatch['label']
                        modal_xs = minibatch['modal_x']
                        depth = minibatch['depth']

                        imgs = imgs.cuda(non_blocking=True)
                        gts = gts.cuda(non_blocking=True)
                        modal_xs = modal_xs.cuda(non_blocking=True)
                        depth = depth.cuda(non_blocking=True)

                        loss, logits = model(imgs, modal_xs, depth, gts)
                        # 将标签和预测展开为 1D 数组
                        label = gts.cpu().numpy().squeeze().flatten()
                        prediction = logits.argmax(1).cpu().numpy().squeeze().flatten()
                        conf = confusion_matrix(y_true=label, y_pred=prediction, labels=list(range(config.num_classes)))
                        conf_total += conf
                        it += 1

                        print('Test: %s, epo %s/%s, iter %s/%s, time %s' %
                              ("Trimamba", epoch, config.nepochs, it, len(test_loader),
                               datetime.now().replace(microsecond=0)-start_datetime))

                # 计算 precision, recall, IoU（假设 compute_score 返回与 test() 中相同的指标）
                precision, recall, IoU = compute_results(conf_total)
                # 若为第一次测试则写入表头
                if epoch == config.checkpoint_start_epoch:
                    with open(testing_results_file, 'w') as f:
                        f.write("# %s, initial lr: %s, batch size: %s, date: %s \n" %
                                ("Trimamba", config.lr, config.batch_size, datetime.now().replace(microsecond=0)))
                        # f.write("# epoch: unlabeled, car, person, bike, curve, car stop, guardrail, color cone, bump, "
                        #         "average(nan_to_num). (Acc %, IoU %)\n")
                        # f.write("# epoch: road, sidewalk, building, wall, fence, pole, traffic_light, traffic_sign, "
                        #         "vegetation, terrain, sky, person, rider, car, truck, bus, train, motorcycle, bicycle"
                        #         "average(nan_to_num). (Acc %, IoU %)\n")
                        f.write("# epoch: unlabeled, car, person, truck, T-lamp, T-sign, building, vegetation, pole, "
                                "average(nan_to_num). (Acc %, IoU %)\n")
                with open(testing_results_file, 'a') as f:
                    f.write(str(epoch) + ': ')
                    # [3, 4, 5, 6, 8, 9, 10, 14]
                    for i in [0, 1, 2, 3, 4, 5, 6, 7, 8]:
                        f.write('%0.4f, %0.4f, ' % (100 * recall[i], 100 * IoU[i]))
                    f.write('%0.4f, %0.4f\n' % (100 * np.mean(np.nan_to_num(recall)), 100 * np.mean(np.nan_to_num(IoU))))
                print('saving testing results.')
                with open(testing_results_file, "r") as file:
                    tb.add_text('testing_results', file.read().replace('\n', '  \n'), epoch)
                model.train()


def validation(val_dataset, model, config, epoch, args, start_datetime):
    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=config.batch_size,
                                             shuffle=False,
                                             num_workers=1,
                                             drop_last=True,
                                             pin_memory=True
                                             )
    model.eval()
    conf_total = np.zeros((config.num_classes, config.num_classes))
    # label_list = ['unlabeled', 'car', 'person', 'bike', 'curve', 'car stop', 'guardrail', 'color cone', 'bump']
    # 使用 config.checkpoint_dir 作为保存结果的目录

    val_batch = iter(val_loader)
    it = 0
    with torch.no_grad():
        for i in range(len(val_loader)):
            minibatch = next(val_batch)
            imgs = minibatch['data']
            gts = minibatch['label']
            modal_xs = minibatch['modal_x']
            depth = minibatch['depth']

            imgs = imgs.cuda(non_blocking=True)
            gts = gts.cuda(non_blocking=True)
            modal_xs = modal_xs.cuda(non_blocking=True)
            depth = depth.cuda(non_blocking=True)

            loss, logits = model(imgs, modal_xs, depth, gts)
            # 将标签和预测展开为 1D 数组
            label = gts.cpu().numpy().squeeze().flatten()
            prediction = logits.argmax(1).cpu().numpy().squeeze().flatten()
            conf = confusion_matrix(y_true=label, y_pred=prediction, labels=list(range(config.num_classes)))
            conf_total += conf
            it += 1

            print('Validation: %s, epo %s/%s, iter %s/%s, time %s' %
                  ("Trimamba", epoch, config.nepochs, it, len(val_loader),
                   datetime.now().replace(microsecond=0) - start_datetime))

    # 计算 precision, recall, IoU（假设 compute_score 返回与 test() 中相同的指标）
    precision, recall, IoU = compute_results(conf_total)

    return np.mean(np.nan_to_num(IoU))


def main(parser):
    train(parser=parser)

# if __name__ == '__main__':
#