import argparse

from Utils.device_utils import get_cuda_devices, get_device_backend

def str2bool(v):
    return v.lower() in ('true')

def get_parameters():

    parser = argparse.ArgumentParser()

    # Model hyper-parameters
    parser.add_argument('--model', type=str, default='sagan', choices=['sagan', 'qgan'])
    parser.add_argument('--adv_loss', type=str, default='wgan-gp', choices=['wgan-gp', 'hinge'])
    parser.add_argument('--imsize', type=int, default=64)
    parser.add_argument('--g_num', type=int, default=5)
    parser.add_argument('--z_dim', type=int, default=128)
    parser.add_argument('--g_conv_dim', type=int, default=64)
    parser.add_argument('--d_conv_dim', type=int, default=64)
    parser.add_argument('--lambda_gp', type=float, default=10)
    parser.add_argument('--qrs_weight', type=float, default=5.0,
                        help='Weight of samples near annotated fetal beats, relative to other samples, '
                             'in the supervised AECG->FECG loss (1 = uniform, the pre-V3 behaviour)')
    parser.add_argument('--version', type=str, default='sagan_1')

    # Training setting
    g_ratio = 1
    d_ratio = 1
    parser.add_argument('--total_step', type=int, default=10000, help='how many times to update the generator')
    parser.add_argument('--d_iters', type=float, default=5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--g_AECG_lr', type=float, default=0.01*g_ratio)
    parser.add_argument('--g_MECG_lr', type=float, default=0.01*g_ratio)
    parser.add_argument('--g_FECG_lr', type=float, default=0.01*g_ratio)
    parser.add_argument('--g_BIAS_lr', type=float, default=0.006*g_ratio)   
    parser.add_argument('--d_AECG_lr', type=float, default=0.01*d_ratio)
    parser.add_argument('--d_MECG_lr', type=float, default=0.01*d_ratio)
    parser.add_argument('--d_FECG_lr', type=float, default=0.01*d_ratio)
    parser.add_argument('--d_BIAS_lr', type=float, default=0.006*d_ratio)
    parser.add_argument('--lr_decay', type=float, default=0.95)
    parser.add_argument('--beta1', type=float, default=0.5)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--device_backend', type=str, default=get_device_backend(), choices=['mps', 'cuda', 'cpu'])
    parser.add_argument('--cuda_devices', type=str, default=get_cuda_devices(), help='CUDA_VISIBLE_DEVICES value, e.g. "0" or "0,1"')

    # Resume / pretrained
    parser.add_argument('--pretrained_model', type=int, default=None,
                        help='Training step to load from models/<version>/ (continues at step+1)')
    parser.add_argument('--resume', type=str2bool, default=False,
                        help='Resume from models/<version>/resume.pth, or the latest checkpoint set if absent')
    parser.add_argument('--resume_save_hours', type=float, default=12.0,
                        help='Hours of elapsed time between rolling resume.pth saves (0 disables)')
    parser.add_argument('--archive_discriminators', type=str2bool, default=False,
                        help='Also write discriminators into the step-numbered archive (they are always in resume.pth)')

    # Misc
    parser.add_argument('--train', type=str2bool, default=True)
    parser.add_argument('--parallel', type=str2bool, default=False)
    parser.add_argument('--dataset', type=str, default='cifar', choices=['lsun', 'celeb'])
    parser.add_argument('--use_tensorboard', type=str2bool, default=False)

    # Path
    parser.add_argument('--image_path', type=str, default='./data')
    parser.add_argument('--log_path', type=str, default='./logs')
    parser.add_argument('--model_save_path', type=str, default='./models')
    parser.add_argument('--sample_path', type=str, default='./samples')
    parser.add_argument('--attn_path', type=str, default='./attn')

    # Step size
    parser.add_argument('--log_step', type=int, default=1)
    parser.add_argument('--sample_step', type=int, default=1)
    parser.add_argument('--model_save_step', type=float, default=1.0)


    return parser.parse_args()
