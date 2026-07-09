import os
os.environ['MKL_SERVICE_FORCE_INTEL'] = "1"
if os.environ.get('DEBUG', False): print('\033[92m'+'Running code in DEBUG mode'+'\033[0m')
import logging

from models import build_model
from processors import build_processor
from utils import set_seed
from runner.runner import Runner

logger = logging.getLogger()


def run(args, model, processor, optimizer, scheduler):
    set_seed(args)

    # 通过处理器生成训练数据加载器，并记录无效样本数
    logger.info("train dataloader generation")
    train_examples, train_features, train_dataloader, args.train_invalid_num = processor.generate_dataloader('train')
    logger.info("dev dataloader generation")
    dev_examples, dev_features, dev_dataloader, args.dev_invalid_num = processor.generate_dataloader('dev')
    logger.info("test dataloader generation")
    test_examples, test_features, test_dataloader, args.test_invalid_num = processor.generate_dataloader('test')

    runner = Runner(
        cfg=args,# 传递配置参数
        data_samples=[train_examples, dev_examples, test_examples],# 数据样本列表
        data_features=[train_features, dev_features, test_features],# 特征列表
        data_loaders=[train_dataloader, dev_dataloader, test_dataloader],# 数据加载器列表
        model=model,# 模型实例
        optimizer=optimizer,
        scheduler=scheduler,# 学习率调度器
        metric_fn_dict=None,
    )
    runner.run()


def main():
    from config_parser import get_args_parser
    args = get_args_parser()# 从配置解析模块获取命令行参数

    if not args.inference_only:# 若非仅推理模式，打印输出目录路径并创建目录（如果不存在）
        print(f"Output full path {os.path.join(os.getcwd(), args.output_dir)}")
        if not os.path.exists(args.output_dir):
            os.makedirs(args.output_dir)
        # 配置日志输出到文件
        logging.basicConfig(
            filename=os.path.join(args.output_dir, "log.txt"),
            format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s', \
            datefmt='%m/%d/%Y %H:%M:%S', level = logging.INFO
            )
    else:# 仅推理模式则只在控制台输出日志
        logging.basicConfig(
            format = '%(asctime)s - %(levelname)s - %(name)s -   %(message)s', \
            datefmt = '%m/%d/%Y %H:%M:%S', level = logging.INFO
            )
    set_seed(args)#设置随机种子

    model, tokenizer, optimizer, scheduler = build_model(args, args.model_type)# 根据配置构建模型、分词器、优化器和学习率调度器
    model.to(args.device)# 将模型移动到指定设备（如GPU）

    processor = build_processor(args, tokenizer)# 构建处理器实例

    logger.info("Training/evaluation parameters %s", args)# 记录训练/评估参数到日志
    run(args, model, processor, optimizer, scheduler)
            

if __name__ == "__main__":
    main()