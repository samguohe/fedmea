import argparse
import logging
import os
import random
import socket
import sys
import wandb
import numpy as np
import psutil
import setproctitle
import torch
import torch.multiprocessing as mp
import time
torch.multiprocessing.set_sharing_strategy('file_system')
# add the FedML root directory to the python path
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "./../../../../")))
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "./../../../")))

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "")))
from fedml_api.distributed.utils.gpu_mapping import mapping_processes_to_gpu_device_from_yaml_file

from fedml_api.data_preprocessing.cifar10_mea.data_loader import load_partition_data_distributed_cifar10

from fedml_api.data_preprocessing.cinic10_mea.data_loader import load_partition_data_distributed_cinic10
from fedml_api.data_preprocessing.svhn_mea.data_loader import load_partition_data_distributed_svhn
from fedml_api.data_preprocessing.fashion_mnist_mea.data_loader import load_partition_data_distributed_fmnist

from fedml_api.model.cv.pretrain_resnet8 import resnet_model
from fedml_api.model.cv.cnn import CNN_FedAvg
from fedml_api.model.cv.cnn import CNN_OriginalFedAvg
from fedml_api.model.cv.pretrain_resnet8 import mobilenetv2s
from fedml_api.model.cv.pretrain_resnet8 import ShuffleNet
from fedml_api.model.cv.resnet_gn import resnet18
from fedml_api.model.cv.dropout_resnet import resnet
from fedml_api.distributed.fedmea.FedAvgAPI import FedML_init, FedML_FedAvg_distributed


def add_args(parser):
    """
    parser : argparse.ArgumentParser
    return a parser added with args required by fit
    """
    # Training settings
    parser.add_argument("--model", type=str, default="resnet8", metavar="N", help="neural network used in training")

    parser.add_argument("--dataset", type=str, default="cifar10", metavar="N", help="dataset used for training")
    parser.add_argument('--d_dataset', type=str, default='cifar10', metavar='N',
                        help='dataset used for distill')
    parser.add_argument('--data_dir', type=str,
                        default='/home/chenzongyi2021/code/FedML/fedml_experiments/standalone/fedavgkd/data',
                        help='data directory')
    #
    # parser.add_argument('--data_dir', type=str,
    #                     default='/home/chenzongyi2021/SimCLR-master/data',
    #                     help='data directory')
    parser.add_argument(
        "--partition_method",
        type=str,
        default="hetero",
        metavar="N",
        help="how to partition the dataset on local workers",
    )

    parser.add_argument(
        "--partition_alpha", type=float, default=0.1, metavar="PA", help="partition alpha (default: 0.5)"
    )

    parser.add_argument(
        "--client_num_in_total", type=int, default=20, metavar="NN", help="number of workers in a distributed cluster"
    )

    parser.add_argument("--client_num_per_round", type=int, default=8, metavar="NN", help="number of workers")

    parser.add_argument(
        "--batch_size", type=int, default=32, metavar="N", help="input batch size for training (default: 64)"
    )

    parser.add_argument("--client_optimizer", type=str, default="sgd", help="SGD with momentum; adam")

    parser.add_argument("--backend", type=str, default="MPI", help="Backend for Server and Client")

    parser.add_argument("--lr", type=float, default=0.1, metavar="LR", help="learning rate (default: 0.001)")

    parser.add_argument("--wd", help="weight decay parameter;", type=float, default=0.001)

    parser.add_argument("--epochs", type=int, default=40, metavar="EP", help="how many epochs will be trained locally")

    parser.add_argument("--comm_round", type=int, default=52, help="how many round of communications we shoud use")

    parser.add_argument(
        "--is_mobile", type=int, default=0, help="whether the program is running on the FedML-Mobile server side"
    )

    parser.add_argument("--frequency_of_the_test", type=int, default=1, help="the frequency of the algorithms")

    parser.add_argument("--gpu_server_num", type=int, default=1, help="gpu_server_num")

    parser.add_argument("--gpu_num_per_server", type=int, default=1, help="gpu_num_per_server")

    parser.add_argument(
        "--gpu_mapping_file",
        type=str,
        default="gpu_mapping.yaml",
        help="the gpu utilization file for servers and clients. If there is no \
                        gpu_util_file, gpu will not be used.",
    )

    parser.add_argument(
        "--gpu_mapping_key", type=str, default="mapping_234", help="the key in gpu utilization file"
    )

    parser.add_argument(
        "--grpc_ipconfig_path",
        type=str,
        default="grpc_ipconfig.csv",
        help="config table containing ipv4 address of grpc server",
    )

    parser.add_argument(
        "--trpc_master_config_path",
        type=str,
        default="trpc_master_config.csv",
        help="config indicating ip address and port of the master (rank 0) node",
    )

    parser.add_argument("--ci", type=int, default=0, help="CI")
    parser.add_argument('--function', type=str, default='fedmea',
                        help='function')
    parser.add_argument('--un_type', type=str, default='var',
                        help='uncertainty type')
    parser.add_argument('--ap', type=float, default='1',
                        help='uncertainty amplification parameter')

    parser.add_argument('--lambda_fedprox', type=float, default='0',
                        help='uncertainty amplification parameter')
    parser.add_argument('--d_epoch', type=int, default=25,
                        help='distill_epoch')

    parser.add_argument('--name', type=str, default='experiment',
                        help='distill_epoch')

    parser.add_argument('--pretrain', type=bool, default=False,
                        help='pretrain')

    parser.add_argument('--model_dir', type=str,
                        default='/home/chenzongyi2021/code/FedML/fedml_api/model/cv/pretrained/resnet8_stl10.pth',
                        help='model directory')
    parser.add_argument('--seed', type=int,
                        default=0,
                        help='random seed')
    parser.add_argument('--d_bs', type=int,
                        default=128,
                        help='distillation batch size')
    parser.add_argument('--d_lr', type=float,
                        default=0.01,
                        help='distillation lr')
    parser.add_argument('--disco', type=bool,
                        default=False,
                        help='use disco')
    parser.add_argument('--tta_lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.001)')
    parser.add_argument('--tta_wd', help='weight decay parameter;', type=float, default=0.0001)
    parser.add_argument('--tta_epochs', type=int, default=10, metavar='EP',
                        help='how many epochs will be trained locally')
    parser.add_argument('--tta_ratio', type=float, default=0.5, metavar='LR',
                        help='tta_ratio(default: 0.001)')

    parser.add_argument('--test_local', type=bool, default=False, metavar='EP',
                        help='test local data')
    parser.add_argument('--test_dir_local', type=bool, default=False, metavar='EP',
                        help='test dir_local')
    parser.add_argument('--tta_round', type=int, default=2, metavar='EP',
                        help='start tta_round dir_local')
    parser.add_argument('--his_len', type=int, default=0, metavar='EP',
                            help='start tta_round dir_local')
    parser.add_argument('--top_k_experts', type=int, default=0, metavar='EP',
                        help='start tta_round dir_local')
    parser.add_argument('--moe', type=bool, default=False, metavar='EP',
                        help='use moe')

    parser.add_argument('--focal_loss', type=bool, default=False, metavar='EP',
                        help='use local focal_loss')

    parser.add_argument('--test_dataset', type=str, default='cifar10_0_1', metavar='EP',
                        help='test_dataset')
    args = parser.parse_args()
    return args


def load_data(args, dataset_name, process_id):
    if dataset_name == "cifar10" and args.d_dataset=="cifar100":
        data_loader = load_partition_data_distributed_cifar10
    elif dataset_name=="cifar10" and args.d_dataset=="cifar100_10":
        data_loader= load_partition_data_distributed_cifar10
    elif dataset_name=="AGnews" and args.d_dataset=="AGnews":
        from fedml_api.data_preprocessing.AGnews.data_loader import load_partition_data_distributed_nlp
        data_loader= load_partition_data_distributed_nlp
    elif dataset_name=="SST2" and args.d_dataset=="SST2":
        from fedml_api.data_preprocessing.AGnews.data_loader import load_partition_data_distributed_nlp
        data_loader= load_partition_data_distributed_nlp
    elif dataset_name=="amazon" and args.d_dataset=="amazon":
        from fedml_api.data_preprocessing.AGnews.data_loader import load_partition_data_distributed_nlp
        data_loader= load_partition_data_distributed_nlp
    elif dataset_name=='cinic10':
        data_loader=load_partition_data_distributed_cinic10
    elif dataset_name=='svhn':
        data_loader=load_partition_data_distributed_svhn
    elif dataset_name=='fmnist':
        data_loader=load_partition_data_distributed_fmnist
    else:
        data_loader = load_partition_data_distributed_cifar10


    if  dataset_name=="AGnews" or dataset_name=="SST2" or dataset_name=="amazon":
        (
            train_data_num,
            test_data_num,
            train_data_global,
            test_data_global,
            train_data_local_num_dict,
            train_data_local_dict,
            test_data_local_dict,
            class_num,
            traindata_cls_counts,net_dataidx_map
        ) = data_loader(
            args.dataset,
            args.data_dir,
            args.partition_method,
            args.partition_alpha,
            args.client_num_in_total,
            args.batch_size,
            args.d_dataset
        )
        dataset = [
            train_data_num,
            test_data_num,
            train_data_global,
            test_data_global,
            train_data_local_num_dict,
            train_data_local_dict,
            test_data_local_dict,
            class_num,
            traindata_cls_counts,net_dataidx_map
        ]
    else:
        (
            train_data_num,
            test_data_num,
            train_data_global,
            test_data_global,
            train_data_local_num_dict,
            train_data_local_dict,
            test_data_local_dict,
            class_num
        ) = data_loader(
            args.dataset,
            args.data_dir,
            args.partition_method,
            args.partition_alpha,
            args.client_num_in_total,
            args.batch_size,
            args.d_dataset,
            args
        )
        dataset = [
            train_data_num,
            test_data_num,
            train_data_global,
            test_data_global,
            train_data_local_num_dict,
            train_data_local_dict,
            test_data_local_dict,
            class_num]
    return dataset


def create_model(args, model_name, output_dim):
    logging.info("create_model. model_name = %s, output_dim = %s" % (model_name, output_dim))
    model = None
    if args.function == 'fedun' or args.function == 'fedun_sk':
        dropout = True
    else:
        dropout = True
    if model_name == "resnet18_gn":
        model = resnet18(class_num=output_dim, drop_out=dropout)
    elif model_name == "resnet8":
        if args.function=="fedet2":
            from fedml_api.model.cv.pretrain_resnet8_fedet import resnet_model as resnet_model_et
            model = resnet_model_et(drop_out=dropout, num_classes=output_dim, block_num=8)
            print(model)
        else:
            model = resnet_model(drop_out=dropout, num_classes=output_dim,block_num=8)
    elif model_name == "resnet18":
        model = resnet_model(drop_out=dropout, num_classes=output_dim,block_num=18)
    elif model_name == "resnet34":
        model = resnet_model(drop_out=dropout, num_classes=output_dim,block_num=34)
    elif model_name == "resnet50":
        model = resnet_model(drop_out=dropout, num_classes=output_dim,block_num=50)
    elif model_name == "mobilenetv2s":
        model = mobilenetv2s(drop_out=dropout, num_classes=output_dim)
    elif model_name == "shufflenet":
        model = ShuffleNet(drop_out=dropout, num_classes=output_dim)
    elif model_name =='cnn' and args.dataset!='fmnist':
        model=CNN_FedAvg()
    elif model_name =='cnn' and args.dataset=='fmnist':
        model = CNN_OriginalFedAvg()

    elif model_name == "distillbert":
        from transformers import AutoModelForSequenceClassification
        from transformers import DistilBertTokenizer, DistilBertModel
        # model = AutoModelForSequenceClassification.from_pretrained("huawei-noah/TinyBERT_General_4L_312D", num_labels=output_dim,
        #                                                        hidden_dropout_prob=0.2)
        model = AutoModelForSequenceClassification.from_pretrained("/home/chenzongyi2021/code/FedML/fedml_api/data_preprocessing/AGnews/distilbert-base-uncased")
    elif model_name == "tinybert" and args.dataset=='AGnews':
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained("/home/chenzongyi2021/code/FedML/fedml_api/data_preprocessing/AGnews/TinyBERT_General_4L_312D", num_labels=output_dim,
                                                               hidden_dropout_prob=0.2)
    elif model_name == "tinybert" and args.dataset=='SST2':
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained("/home/chenzongyi2021/code/FedML/fedml_api/data_preprocessing/AGnews/TinyBERT_General_4L_312D_sst", num_labels=output_dim,
                                                               hidden_dropout_prob=0.2)
    elif model_name == "tinybert" and args.dataset=='amazon':
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained("/home/chenzongyi2021/code/FedML/fedml_api/data_preprocessing/AGnews/TinyBERT_General_4L_312D_amazon", num_labels=output_dim,
                                                               hidden_dropout_prob=0.2)
    return model


if __name__ == "__main__":
    # quick fix for issue in MacOS environment: https://github.com/openai/spinningup/issues/16
    if sys.platform == "darwin":
        os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

    # initialize distributed computing (MPI)
    comm, process_id, worker_number = FedML_init()
    # worker_number=11
    # parse python script input parameters
    parser = argparse.ArgumentParser()
    args = add_args(parser)
    logging.info(args)

    # customize the process name
    str_process_name = str(args.function)+" (distributed):" + str(process_id)
    setproctitle.setproctitle(str_process_name)

    # customize the log format
    # logging.basicConfig(level=logging.INFO,
    logging.basicConfig(
        level=logging.DEBUG,
        format=str(process_id) + " - %(asctime)s %(filename)s[line:%(lineno)d] %(levelname)s %(message)s",
        datefmt="%a, %d %b %Y %H:%M:%S",
    )
    hostname = socket.gethostname()
    logging.info(
        "#############process ID = "
        + str(process_id)
        + ", host name = "
        + hostname
        + "########"
        + ", process ID = "
        + str(os.getpid())
        + ", process Name = "
        + str(psutil.Process(os.getpid()))
    )

    # initialize the wandb machine learning experimental tracking platform (https://www.wandb.com/).
    if process_id == 0:
        wandb.init(
            project="(Fedmea_model)"+str(args.dataset)+"-dir" + str(args.model),
            name=" -func " + str(args.function)+ " -name " + str(args.name)+" -seed " + str(args.seed)+" -seed " + str(args.test_dataset),
            config=args,
        )
        # wandb.init(
        #     project="(nlp)"+str(args.dataset)+"-resnet8-a" + str(args.partition_alpha),
        #     name=" -func " + str(args.function)+ " -name " + str(args.name)+" -seed " + str(args.seed)+" -d_lr " + str(args.d_lr)+" -d_bs " + str(args.d_bs),
        #     config=args
        # )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True

    # Please check "GPU_MAPPING.md" to see how to define the topology
    logging.info("process_id = %d, size = %d" % (process_id, worker_number))
    device = mapping_processes_to_gpu_device_from_yaml_file(
        process_id, worker_number, args.gpu_mapping_file, args.gpu_mapping_key
    )

    # load data
    dataset = load_data(args, args.dataset, process_id)
    if  args.dataset=="AGnews" or args.dataset=="SST2" or args.dataset=="amazon":
        [
            train_data_num,
            test_data_num,
            train_data_global,
            test_data_global,
            train_data_local_num_dict,
            train_data_local_dict,
            test_data_local_dict,
            class_num,
            traindata_cls_counts,net_dataidx_map
        ] = dataset
        args.traindata_cls_counts = traindata_cls_counts
        args.net_dataidx_map=net_dataidx_map
        args.class_num=class_num
    else:
        [
            train_data_num,
            test_data_num,
            train_data_global,
            test_data_global,
            train_data_local_num_dict,
            train_data_local_dict,
            test_data_local_dict,
            class_num,
        ] = dataset
        args.class_num = class_num
    # create model.
    # Note if the model is DNN (e.g., ResNet), the training will be very slow.
    # In this case, please use our FedML distributed version (./fedml_experiments/distributed_fedavg)

    model = create_model(args, model_name=args.model, output_dim=dataset[7])
    if args.pretrain:
        loaded_state = torch.load(
            args.model_dir,
            map_location='cpu')
        loaded_layers = [key for key in loaded_state if key in model.state_dict()]
        model.load_state_dict(loaded_state, strict=False)

    # start distributed training
    FedML_FedAvg_distributed(
        process_id,
        worker_number,
        device,
        comm,
        model,
        train_data_num,
        train_data_global,
        test_data_global,
        train_data_local_num_dict,
        train_data_local_dict,
        test_data_local_dict,
        args,
    )
