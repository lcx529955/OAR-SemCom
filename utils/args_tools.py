import yaml
import sys

def load_config_yaml(config_path):
    """从 YAML 文件加载配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def apply_config_to_args(args, config, cli_args=None):
    """将 YAML 配置应用到 args
    
    Args:
        args: argparse.Namespace 对象
        config: 从 YAML 加载的配置字典
        cli_args: 命令行参数列表 (默认: sys.argv)，用于检测哪些参数是显式指定的
    
    优先级: 命令行显式指定 > YAML 配置 > argparse 默认值
    """
    if cli_args is None:
        cli_args = sys.argv[1:]  # 获取命令行参数（去掉脚本名）
    
    # 基本设置
    if 'mode' in config and '--mode' not in cli_args:
        args.mode = config['mode']
    
    # 训练参数
    if 'training' in config:
        t = config['training']
        if 'num_epochs' in t and '--num_epochs' not in cli_args:
            args.num_epochs = t['num_epochs']
        if 'batch_size' in t and '--batch_size' not in cli_args:
            args.batch_size = t['batch_size']
        if 'lr' in t and '--lr' not in cli_args:
            args.lr = t['lr']
        if 'weight_decay' in t and '--weight_decay' not in cli_args:
            args.weight_decay = t['weight_decay']
        if 'grad_clip' in t and '--grad_clip' not in cli_args:
            args.grad_clip = t['grad_clip']
        if 'obj_head_lr_scale' in t and '--obj_head_lr_scale' not in cli_args:
            args.obj_head_lr_scale = t['obj_head_lr_scale']
        if 'head_lr_scale' in t and '--head_lr_scale' not in cli_args:
            args.head_lr_scale = t['head_lr_scale']
        if 'task_loss_weight' in t and '--task_loss_weight' not in cli_args:
            args.task_loss_weight = t['task_loss_weight']
    
    # 训练阶段
    if 'stage' in config:
        s = config['stage']
        if 'training_stage' in s and '--training_stage' not in cli_args:
            args.training_stage = s['training_stage']
        if 'comm_training_stage' in s and '--comm_training_stage' not in cli_args:
            args.comm_training_stage = s['comm_training_stage']
    
    # 通信信道参数
    if 'channel' in config:
        c = config['channel']
        if 'snr_db' in c and '--snr_db' not in cli_args:
            args.snr_db = c['snr_db']
        if 'snr_mode' in c and '--snr_mode' not in cli_args:
            args.snr_mode = c['snr_mode']
        if 'snr_min' in c and '--snr_min' not in cli_args:
            args.snr_min = c['snr_min']
        if 'snr_max' in c and '--snr_max' not in cli_args:
            args.snr_max = c['snr_max']
        if 'bandwidth_mode' in c and '--bandwidth_mode' not in cli_args:
            args.bandwidth_mode = c['bandwidth_mode']
        if 'bandwidth_weights' in c and '--bandwidth_weights' not in cli_args:
            args.bandwidth_weights = c['bandwidth_weights']
        if 'disable_noise' in c and '--disable_noise' not in cli_args:
            args.disable_noise = c['disable_noise']
    
    # LoRA 设置
    if 'lora' in config:
        l = config['lora']
        if 'use_lora' in l and '--use_lora' not in cli_args:
            args.use_lora = l['use_lora']
        if 'lora_rank' in l and '--lora_rank' not in cli_args:
            args.lora_rank = l['lora_rank']
        if 'lora_alpha' in l and '--lora_alpha' not in cli_args:
            args.lora_alpha = l['lora_alpha']
        if 'lora_dropout' in l and '--lora_dropout' not in cli_args:
            args.lora_dropout = l['lora_dropout']
        if 'lora_training_stage' in l and '--lora_training_stage' not in cli_args:
            args.lora_training_stage = l['lora_training_stage']
        if 'lora_task_sampling' in l and '--lora_task_sampling' not in cli_args:
            args.lora_task_sampling = l['lora_task_sampling']
        if 'lora_task_weights' in l and '--lora_task_weights' not in cli_args:
            args.lora_task_weights = l['lora_task_weights']
    
    # 损失权重
    if 'loss' in config:
        lo = config['loss']
        if 'lambda_cls' in lo and '--lambda_cls' not in cli_args:
            args.lambda_cls = lo['lambda_cls']
        if 'lambda_attr' in lo and '--lambda_attr' not in cli_args:
            args.lambda_attr = lo['lambda_attr']
        if 'lambda_rel' in lo and '--lambda_rel' not in cli_args:
            args.lambda_rel = lo['lambda_rel']
    
    # 模型配置
    if 'model' in config:
        m = config['model']
        if 'n_facts' in m and '--n_facts' not in cli_args:
            args.n_facts = m['n_facts']
        if 'd_model' in m and '--d_model' not in cli_args:
            args.d_model = m['d_model']
        if 'd_compress' in m and '--d_compress' not in cli_args:
            args.d_compress = m['d_compress']
        if 'freeze_img_backbone' in m and '--freeze_img_backbone' not in cli_args:
            args.freeze_img_backbone = m['freeze_img_backbone']
        if 'freeze_bert_layers' in m and '--freeze_bert_layers' not in cli_args:
            args.freeze_bert_layers = m['freeze_bert_layers']
    
    # 检查点
    if 'checkpoint' in config:
        ck = config['checkpoint']
        if 'resume' in ck and ck['resume'] and '--resume' not in cli_args:
            args.resume = ck['resume']
        if 'auto_resume' in ck and '--auto_resume' not in cli_args:
            args.auto_resume = ck['auto_resume']
    
    return args
