import copy
import logging
import os
import random
import time
import numpy as np
import torch
import wandb
from collections import defaultdict
from .utils import transform_list_to_tensor
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.cluster import MeanShift
from sklearn.cluster import *
from sklearn.preprocessing import MinMaxScaler
from torch import nn

class FedAVGAggregator(object):

    def __init__(self, train_global, test_global, all_train_data_num,
                 train_data_local_dict, test_data_local_dict, train_data_local_num_dict, worker_num, device,
                 args, model_trainer):
        self.trainer = model_trainer

        self.args = args
        self.train_global = train_global
        self.test_global = test_global
        self.val_global = self._generate_validation_set()
        self.all_train_data_num = all_train_data_num
        self.cluster_weights_list=[]

        # self.cluster_weights = torch.tensor([0])
        self.train_data_local_dict = train_data_local_dict
        self.test_data_local_dict = test_data_local_dict
        self.train_data_local_num_dict = train_data_local_num_dict
        self.client_cluster_idx = defaultdict()
        self.clients_cluster_ids = defaultdict()
        self.worker_num = worker_num
        self.device = device
        self.model_dict = dict()
        self.sample_num_dict = dict()
        self.flag_client_model_uploaded_dict = dict()
        self.cluster_models = defaultdict()
        self.client_indexes=[]
        for idx in range(self.worker_num):
            self.flag_client_model_uploaded_dict[idx] = False

    def get_global_model_params(self):
        return self.trainer.get_model_params()

    def set_global_model_params(self, model_parameters):
        self.trainer.set_model_params(model_parameters)

    def add_local_trained_result(self, index, model_params, sample_num):
        logging.info("add_model. index = %d" % index)
        self.model_dict[index] = model_params
        self.sample_num_dict[index] = sample_num
        self.flag_client_model_uploaded_dict[index] = True

    def check_whether_all_receive(self):
        logging.debug("worker_num = {}".format(self.worker_num))
        for idx in range(self.worker_num):
            if not self.flag_client_model_uploaded_dict[idx]:
                return False
        for idx in range(self.worker_num):
            self.flag_client_model_uploaded_dict[idx] = False
        return True

    def aggregate(self):
        model_list = []
        training_num = 0
        model_dict = copy.deepcopy(self.model_dict)
        for idx in range(self.worker_num):
            if self.args.is_mobile == 1:
                self.model_dict[idx] = transform_list_to_tensor(model_dict[idx])
            model_list.append((self.sample_num_dict[idx], model_dict[idx]))
            training_num += self.sample_num_dict[idx]

        logging.info("len of self.model_dict[idx] = " + str(len(model_dict)))

        # logging.info("################aggregate: %d" % len(model_list))
        (num0, averaged_params) = model_list[0]
        for k in averaged_params.keys():
            for i in range(0, len(model_list)):
                local_sample_number, local_model_params = model_list[i]
                w = local_sample_number / training_num
                if i == 0:
                    averaged_params[k] = local_model_params[k] * w
                else:
                    averaged_params[k] += local_model_params[k] * w

        # update the global model which is cached at the server side
        self.set_global_model_params(averaged_params)

        return averaged_params

    def client_sampling(self, round_idx, client_num_in_total, client_num_per_round):
        if client_num_in_total == client_num_per_round:
            client_indexes = [client_index for client_index in range(client_num_in_total)]
        else:
            num_clients = min(client_num_per_round, client_num_in_total)
            np.random.seed(round_idx)  # make sure for each comparison, we are selecting the same clients each round
            client_indexes = np.random.choice(range(client_num_in_total), num_clients, replace=False)
        logging.info("client_indexes = %s" % str(client_indexes))
        self.client_indexes=client_indexes
        return client_indexes

    def save_local_model(self, round_idx):
        model_dict = copy.deepcopy(self.model_dict)
        model_dir = '/home/chenzongyi2021/code/FedML/fedml_experiments/distributed/uncertainty/save_feduslmodel/loacl_model' + str(
            round_idx)
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        i = 0
        for local_model in model_dict:
            torch.save(model_dict[local_model],
                       '/home/chenzongyi2021/code/FedML/fedml_experiments/distributed/uncertainty/save_feduslmodel/loacl_model' + str(
                           round_idx) + '/loacl_model' + str(i) + '.pth')
            i += 1

    def _generate_validation_set(self, num_samples=10000):
        if self.args.dataset.startswith("stackoverflow"):
            test_data_num = len(self.test_global.dataset)
            sample_indices = random.sample(range(test_data_num), min(num_samples, test_data_num))
            subset = torch.utils.data.Subset(self.test_global.dataset, sample_indices)
            sample_testset = torch.utils.data.DataLoader(subset, batch_size=self.args.batch_size)
            return sample_testset
        else:
            return self.test_global

    def test_on_server_for_all_clients(self, round_idx):
        if self.trainer.test_on_the_server(self.train_data_local_dict, self.test_data_local_dict, self.device,
                                           self.args):
            return
        test_acc = 0
        if round_idx % self.args.frequency_of_the_test == 0 or round_idx == self.args.comm_round - 1:
            logging.info("################test_on_server_for_all_clients : {}".format(round_idx))

            # test data
            test_num_samples = []
            test_tot_corrects = []
            test_losses = []
            for client_idx in range(self.args.client_num_in_total):
                # train data
                # todo fedmea
                logging.info("test_dl_global number = " + str(len(self.test_global)))

                # client_cluster_idx = self.client_cluster_idx[self.client_indexes[client_idx]]
                # model_global_idx = self.cluster_models[client_cluster_idx]
                # metrics = self.trainer.test_model(self.test_data_local_dict[client_idx], self.device, model_global_idx, self.args)
                # test_tot_correct, test_num_sample, test_loss = metrics['test_correct'],metrics['test_total'],metrics['test_loss']


                # test_c_acc = test_tot_correct / test_num_sample
                # logging.info("##################client:client_idx: {},client_cluster_idx: {},test_c_acc: {}".format(client_idx,client_cluster_idx,test_c_acc))

                metrics = self.trainer.test(self.test_global, self.device,  self.args)
                test_tot_correct, test_num_sample, test_loss = metrics['test_correct'],metrics['test_total'],metrics['test_loss']

                test_tot_corrects.append(copy.deepcopy(test_tot_correct))
                test_num_samples.append(copy.deepcopy(test_num_sample))
                test_losses.append(copy.deepcopy(test_loss))

            test_acc = sum(test_tot_corrects) / sum(test_num_samples)
            test_loss = sum(test_losses) / sum(test_num_samples)
            wandb.log({"Test/Acc": test_acc, "round": round_idx})
            wandb.log({"Test/Loss": test_loss, "round": round_idx})
            stats = {'test_acc': test_acc, 'test_loss': test_loss}
            logging.info(stats)
            return test_acc


    def _tta_test_on_all_clients(self, round_idx):
        if self.trainer.test_on_the_server(self.train_data_local_dict, self.test_data_local_dict, self.device,
                                           self.args):
            return
        test_acc = 0
        if (round_idx % self.args.frequency_of_the_test == 0 or round_idx == self.args.comm_round - 1) and round_idx>=self.args.tta_round:
            logging.info("################test_on_server_for_all_clients : {}".format(round_idx))
            # train_num_samples = []
            # train_tot_corrects = []
            # train_losses = []



            self.cluster_weights = self._tta(copy.deepcopy(self.cluster_models))
            # 取反掩码，将除了topk值之外的所有元素置零
            # mask_inverted = ~mask.bool()
            # x_zeroed_except_topk = x.masked_fill(mask_inverted, 0)


            # logging.info(self.cluster_weights)
            if not self.args.test_dir_local:
                # logging.info(self.cluster_weights)
                self.cluster_weights_list.append(copy.deepcopy(self.cluster_weights))
                # logging.info("o",self.cluster_weights)

                if self.args.his_len and self.args.top_k_experts:
                    his_len=self.args.his_len
                    if len(self.cluster_weights_list)>his_len:
                        timely_weight=torch.zeros_like(self.cluster_weights)
                        for his_weight in self.cluster_weights_list[-his_len:]:
                        # timely_weight = torch.cat(self.cluster_weights_list[-2:])
                        # logging.info(timely_weight)
                        # timely_weight=torch.mean(timely_weight, dim=0)
                            timely_weight+=his_weight
                        timely_weight=timely_weight/his_len

                        top_k_experts = self.args.top_k_experts
                        topk_values, topk_indices = torch.topk(timely_weight, k=top_k_experts, sorted=True)

                        # 创建一个与x相同形状的掩码张量，将topk索引处的元素设为1，其余设为0
                        mask = torch.zeros_like(timely_weight)
                        mask[topk_indices] = 1
                        timely_weight = timely_weight * mask

                        self.cluster_weights=timely_weight
                        logging.info("history weight  {} ".format(str(self.cluster_weights)))


            # for client_idx in range(self.args.client_num_in_total):
            #     # train data
            #     metrics = self.trainer.test(self.train_data_local_dict[client_idx], self.device, self.args)
            #
            #
            #     train_tot_correct, train_num_sample, train_loss = metrics['test_correct'], metrics['test_total'], \
            #                                                       metrics['test_loss']
            #     train_tot_corrects.append(copy.deepcopy(train_tot_correct))
            #     train_num_samples.append(copy.deepcopy(train_num_sample))
            #     train_losses.append(copy.deepcopy(train_loss))
            #
            #     """
            #     Note: CI environment is CPU-based computing.
            #     The training speed for RNN training is to slow in this setting, so we only test a client to make sure there is no programming error.
            #     """
            #     if self.args.ci == 1:
            #         break
            #
            # # test on training dataset
            # train_acc = sum(train_tot_corrects) / sum(train_num_samples)
            # train_loss = sum(train_losses) / sum(train_num_samples)
            # wandb.log({"Train/Acc": train_acc, "round": round_idx})
            # wandb.log({"Train/Loss": train_loss, "round": round_idx})
            # stats = {'training_acc': train_acc, 'training_loss': train_loss}
            # logging.info(stats)

            """
            # test on local client

            for client_idx in range(self.args.client_num_in_total):
                # train data
                # todo fedmea
                num_classes = self.args.class_num
                metrics = self.trainer.test_model(self.test_global,self.device, self.model_dict[client_idx],
                                                            self.args )
                test_tot_correct, test_num_sample, test_loss = metrics[
                                                                                                                   'test_correct'], \
                                                                                                               metrics[
                                                                                                                   'test_total'], \
                                                                                                               metrics[
                                                                                                                   'test_loss']

                test_c_acc = test_tot_correct / test_num_sample
                stats = {'test_acc': test_c_acc, 'test_loss': test_loss}
                logging.info("##################client: {}".format(client_idx))
                logging.info(stats)
            """

            #
            # logging.info(self.cluster_weights)
            # test global data
            test_num_samples = []
            test_tot_corrects = []
            test_losses = []
            # test_aucs = []
            # test_recalls = []
            # test_precisions = []
            # test_F1s = []

            for client_idx in range(self.args.client_num_in_total):
                # train data
                # todo fedmea
                num_classes = self.args.class_num

                # logging.info(self.cluster_weights)
                if self.args.test_dir_local:
                    metrics = self.trainer._tta_test_validation(self.test_global[client_idx], self.cluster_models, num_classes,self.cluster_weights[client_idx], self.device)
                else:
                    # logging.info(self.cluster_weights)
                    metrics = self.trainer._tta_test_validation(self.test_global, self.cluster_models,num_classes, self.cluster_weights, self.device)
                test_tot_correct, test_num_sample, test_loss= metrics['test_correct'], metrics['test_total'],metrics['test_loss']
                # test_tot_correct, test_num_sample, test_loss, test_auc, test_recall, test_precision, test_F1 = metrics[
                #                                                                                                    'test_correct']
                #                                                                                                metrics[
                #                                                                                                    'test_total'], \
                #                                                                                                metrics[
                #                                                                                                    'test_loss'], \
                #                                                                                                metrics[
                #                                                                                                    'test_auc'], \
                #                                                                                                metrics[
                #                                                                                                    'test_recall'], \
                #                                                                                                metrics[
                #                                                                                                    'test_precision'], \
                #                                                                                                metrics[
                #                                                                                                    'test_F1']
                test_tot_corrects.append(copy.deepcopy(test_tot_correct))
                test_num_samples.append(copy.deepcopy(test_num_sample))
                test_losses.append(copy.deepcopy(test_loss))

                # todo 计算次数
                if client_idx>=0:
                    break
                # test_aucs.append(copy.deepcopy(test_auc))
                # test_recalls.append(copy.deepcopy(test_recall))
                # test_precisions.append(copy.deepcopy(test_precision))
                # test_F1s.append(copy.deepcopy(test_F1))

            # test on test dataset
            # test_avg_auc = sum(test_aucs) / int(self.args.client_num_in_total)
            # test_avg_recall = sum(test_recalls) / int(self.args.client_num_in_total)
            # test_avg_precision = sum(test_precisions) / int(self.args.client_num_in_total)
            # test_avg_F1 = sum(test_F1s) / int(self.args.client_num_in_total)

            test_std_dev = np.std([test_tot_corrects[i]/test_num_samples[i] for i in range(len(test_tot_corrects))], ddof=1)

            test_acc = sum(test_tot_corrects) / sum(test_num_samples)
            test_loss = sum(test_losses) / sum(test_num_samples)
            wandb.log({"Test/Acc": test_acc, "round": round_idx})
            wandb.log({"Test/Loss": test_loss, "round": round_idx})
            wandb.log({"Test/StdDev": test_std_dev, "round": round_idx})
            # wandb.log({"Test/Auc(Avg)": test_avg_auc, "round": round_idx})
            # wandb.log({"Test/Recall(Avg)": test_avg_recall, "round": round_idx})
            # wandb.log({"Test/Precision(Avg)": test_avg_precision, "round": round_idx})
            # wandb.log({"Test/F1(Avg)": test_avg_F1, "round": round_idx})
            stats = {'test_acc': test_acc, 'test_loss': test_loss,"test_std_dev":test_std_dev}
            # stats = {'test_acc': test_acc, 'test_loss': test_loss, 'test_avg_auc': test_avg_auc,
            #          'test_avg_recall': test_avg_recall, 'test_avg_precision': test_avg_precision,
            #          'test_avg_F1': test_avg_F1}
            logging.info(stats)
        return test_acc

    def _tta_moe_test_on_all_clients(self, round_idx):
        if self.trainer.test_on_the_server(self.train_data_local_dict, self.test_data_local_dict, self.device,
                                           self.args):
            return
        test_acc = 0
        if round_idx % self.args.frequency_of_the_test == 0 or round_idx == self.args.comm_round - 1:
            logging.info("################test_on_server_for_all_clients : {}".format(round_idx))
            self.moe_layer = self._moe_tta(self.cluster_models)

            # test global data
            test_num_samples = []
            test_tot_corrects = []
            test_losses = []

            for client_idx in range(self.args.client_num_in_total):
                # train data
                # todo fedmea
                cluster_modules=[]
                for j in self.cluster_models.keys():
                    # todo 这个是参数字典
                    init_cluster_model = copy.deepcopy(self.trainer.get_model())
                    local_model_dict = copy.deepcopy(self.cluster_models[j])

                    init_cluster_model.load_state_dict(local_model_dict)
                    init_cluster_model.to(self.device)
                    cluster_modules.append(init_cluster_model)
                self.moe_layer.experts=nn.ModuleList(cluster_modules)
                metrics = self.trainer._tta_moe_test_validation(self.test_global,
                                                            self.moe_layer, self.device)
                test_tot_correct, test_num_sample, test_loss = metrics['test_correct'],  metrics['test_total'], metrics['test_loss'],
                test_tot_corrects.append(copy.deepcopy(test_tot_correct))
                test_num_samples.append(copy.deepcopy(test_num_sample))
                test_losses.append(copy.deepcopy(test_loss))


            test_acc = sum(test_tot_corrects) / sum(test_num_samples)
            test_loss = sum(test_losses) / sum(test_num_samples)
            wandb.log({"Test/Acc": test_acc, "round": round_idx})
            wandb.log({"Test/Loss": test_loss, "round": round_idx})
            stats = {'test_acc': test_acc, 'test_loss': test_loss}
            logging.info(stats)
        return test_acc


    def test_on_server_for_fedet(self, round_idx, server_model):
        test_acc = 0
        if round_idx % self.args.frequency_of_the_test == 0 or round_idx == self.args.comm_round - 1:
            logging.info("################test_on_server_for_all_clients : {}".format(round_idx))
            train_num_samples = []
            train_tot_corrects = []
            train_losses = []
            for client_idx in range(self.args.client_num_in_total):
                # train data
                # metrics = self.trainer.test_fedet(self.train_data_local_dict[client_idx], self.device, self.args,
                #                                   server_model)
                metrics = self.trainer.test(self.train_data_local_dict[client_idx], self.device, self.args
                                            )
                train_tot_correct, train_num_sample, train_loss = metrics['test_correct'], metrics['test_total'], \
                                                                  metrics['test_loss']
                train_tot_corrects.append(copy.deepcopy(train_tot_correct))
                train_num_samples.append(copy.deepcopy(train_num_sample))
                train_losses.append(copy.deepcopy(train_loss))

                """
                Note: CI environment is CPU-based computing. 
                The training speed for RNN training is to slow in this setting, so we only test a client to make sure there is no programming error.
                """
                if self.args.ci == 1:
                    break

            # test on training dataset
            train_acc = sum(train_tot_corrects) / sum(train_num_samples)
            train_loss = sum(train_losses) / sum(train_num_samples)
            wandb.log({"Train/Acc": train_acc, "round": round_idx})
            wandb.log({"Train/Loss": train_loss, "round": round_idx})
            stats = {'training_acc': train_acc, 'training_loss': train_loss}
            logging.info(stats)

            # test data
            test_num_samples = []
            test_tot_corrects = []
            test_losses = []

            for client_idx in range(self.args.client_num_in_total):
                # train data
                metrics = self.trainer.test_fedet(self.test_data_local_dict[client_idx], self.device, self.args,
                                                  server_model)
                # metrics = self.trainer.test(self.test_data_local_dict[client_idx], self.device, self.args)
                test_tot_correct, test_num_sample, test_loss = metrics['test_correct'], metrics['test_total'], metrics[
                    'test_loss']
                test_tot_corrects.append(copy.deepcopy(test_tot_correct))
                test_num_samples.append(copy.deepcopy(test_num_sample))
                test_losses.append(copy.deepcopy(test_loss))

            # test on test dataset
            test_acc = sum(test_tot_corrects) / sum(test_num_samples)
            test_loss = sum(test_losses) / sum(test_num_samples)
            wandb.log({"Test/Acc": test_acc, "round": round_idx})
            wandb.log({"Test/Loss": test_loss, "round": round_idx})
            stats = {'test_acc': test_acc, 'test_loss': test_loss}
            logging.info(stats)
        return test_acc


    def knowledge_distill(self, round_idx):
        start_time = time.time()
        logging.info('begin distill')
        logging.info(self.sample_num_dict)
        np.random.seed(round_idx)  # make sure for each comparison, we are selecting the same clients each round
        client_indexes = np.random.choice(range(self.args.client_num_in_total), int(self.worker_num),
                                          replace=False).tolist()
        client_weight = self._client_num_weight(client_indexes)
        if self.args.function == 'fedun_sk' or self.args.function == 'feddf_sk':
            if self.args.dataset == 'AGnews' or self.args.dataset == 'SST2' or self.args.dataset == 'amazon':
                from fedml_api.standalone.uncertainty.KnowledgeDistiller_nlp_sk import KnowledgeDistiller
            else:
                from fedml_api.standalone.uncertainty.KnowledgeDistiller_cifar_sk import KnowledgeDistiller
        elif self.args.function == 'fedet':
            from fedml_api.standalone.uncertainty.KnowledgeDistiller_cifar_et import KnowledgeDistiller
        else:
            if self.args.dataset == 'AGnews' or self.args.dataset == 'SST2' or self.args.dataset == 'amazon':
                from fedml_api.standalone.uncertainty.KnowledgeDistiller_nlp import KnowledgeDistiller
            else:
                from fedml_api.standalone.uncertainty.KnowledgeDistiller_cifar import KnowledgeDistiller

        if self.args.function == 'feddf_cls_weight':
            kd = KnowledgeDistiller(
                copy.deepcopy(self.train_global),
                self.args,
                batch_size=self.args.d_bs,
                method="cls_weight",
                device=self.device,
                round_idx=round_idx,
                sample_num_dict=copy.deepcopy(self.sample_num_dict),
                client_weight=client_weight,
                client_indexes=client_indexes
            )
        else:
            kd = KnowledgeDistiller(
                copy.deepcopy(self.train_global),
                self.args,
                batch_size=self.args.d_bs,
                method="avglogits",
                device=self.device,
                round_idx=round_idx,
                sample_num_dict=copy.deepcopy(self.sample_num_dict),
            )
        # logging.info('begin distill')
        client_model_list = []
        # logging.info(self.trainer.get_model_params())
        # logging.info(self.trainer.get_model())
        init_model = copy.deepcopy(self.trainer.get_model())
        local_model_dict = copy.deepcopy(self.model_dict)
        for idx in range(self.worker_num):
            if self.args.is_mobile == 1:
                self.model_dict[idx] = transform_list_to_tensor(local_model_dict[idx])
            init_model.load_state_dict(local_model_dict[idx])
            client_model_list.append(copy.deepcopy(init_model))
        avg_model = kd.distillKnowledge(client_model_list, copy.deepcopy(self.trainer.get_model()))
        avg_model_param = avg_model.cpu().state_dict()
        self.set_global_model_params(avg_model_param)
        end_time = time.time()
        logging.info("aggregate time cost: %d" % (end_time - start_time))
        return avg_model_param


    def cluster(self, round_idx):
        # todo fedmea
        model_list = []
        training_num = 0
        model_dict = copy.deepcopy(self.model_dict)
        for idx in range(self.worker_num):
            if self.args.is_mobile == 1:
                self.model_dict[idx] = transform_list_to_tensor(model_dict[idx])
            model_list.append((self.sample_num_dict[idx], model_dict[idx]))
            training_num += self.sample_num_dict[idx]

        logging.info("len of self.model_dict[idx] = " + str(len(model_dict)))
        # (num0, averaged_params) = model_list[0]
        # self.clients_cluster_ids = self._Kmeans_plusplus(model_list, self.device)
        if round_idx == 0:
            # self.clients_cluster_ids = self._Kmeans_sk(model_list)
            self.clients_cluster_ids = self._Kmeans_plusplus(model_list, self.device)
            # self.clients_cluster_ids=[[0], [1], [2], [3],[4], [5], [6], [7], [8], [9]]

        logging.info(self.clients_cluster_ids)
        model_global_update = self._model_aggregate(copy.deepcopy(model_list))
        # self.model_trainer.set_model_params(model_global_update)
        self.cluster_models = defaultdict()
        for i in range(len(self.clients_cluster_ids)):
            for client_id in self.clients_cluster_ids[i]:
                self.client_cluster_idx[client_id] = i

            cluster_model = self._model_aggregate([model_list[id] for id in self.clients_cluster_ids[i]])
            # todo 测试只聚合分类
            # for k in cluster_model.keys():
            #     if 'classification_layer' not in k:
            #         cluster_model[k].copy_(model_global_update[k])

            self.cluster_models[i] = cluster_model
        # todo 是否加一个全局模型
        # self.cluster_models['global']=model_global_update
        return model_global_update


    def _load_clients(self, client_model):
        model_states = [[] for _ in range(len(client_model))]
        for i in range(len(client_model)):
            local_sample_number, local_model_params = client_model[i]
            for name in local_model_params.keys():
                if 'classification_layer' in name:
                    a = local_model_params[name].view(-1).tolist()
                    model_states[i].extend(a)
        return model_states


    def _Kmeans_sk(self, client_model):
        clients = self._load_clients(client_model)
        # logging.info(self._svd_dis(10, clients))

        # logging.info(self._svd_dis(10, clients))
        # pca = PCA(n_components=10)  # 实例化
        #
        # clients1 = pca.fit_transform(copy.deepcopy(clients))
        # logging.info(self._svd_dis(10, clients1))

        pca = PCA(n_components=4)  # 实例化

        clients = pca.fit_transform(clients)  # 拟合模型

        # logging.info(clients)
        # clients = MinMaxScaler().fit_transform(clients)
        # logging.info(clients)
        # meanshift = MeanShift(bandwidth=0.01).fit(clients)
        # from sklearn.preprocessing import MaxAbsScaler
        # from sklearn.preprocessing import RobustScaler
        # from sklearn.preprocessing import StandardScaler
        # uncertainty_nm = MaxAbsScaler().fit_transform(clients)
        # logging.info(uncertainty_nm)
        # uncertainty_nm1 = StandardScaler().fit_transform(clients)
        # logging.info(uncertainty_nm1)
        # clients = RobustScaler().fit_transform(clients)
        # logging.info(clients)

        # logging.info('#############形状############')
        # logging.info(np.array(clients).shape)
        # x_new = pca.transform(clients)

        # kmeans
        # kmeans = KMeans(n_clusters=k, random_state=0,max_iter=300).fit(clients)
        # cluster_label = kmeans.labels_

        # mean-shift
        meanshift = MeanShift().fit(clients)
        cluster_label = meanshift.labels_
        logging.info(cluster_label)
        # dbscan
        # dbscan = DBSCAN(min_samples=2).fit(clients)
        # cluster_label = dbscan.labels_
        # logging.info(cluster_label)
        # sc
        # sc = SpectralClustering(n_clusters=5).fit(clients)
        # cluster_label = sc.labels_

        # ac
        # ac = AgglomerativeClustering(n_clusters=5, affinity='cosine', linkage='average').fit(clients)
        # cluster_label = ac.labels_
        k = max(cluster_label) + 1
        indexes = []
        for i in range(k):
            index = []
            for j, lb in enumerate(cluster_label):
                if lb == i:
                    index.append(j)
            indexes.append(index)
        return indexes


    def _Kmeans_plusplus(self, client_model, device):
        clients = self._load_clients(client_model)
        clients = torch.tensor(clients).to(device)
        n_clients = len(client_model)
        distance = self._distance_matrix(n_clients, clients)
        clients = torch.tensor(distance)

        # k = self._svd_dis(n_clients, clients)
        k = 5

        initial_model = [clients[0]]
        # print(initial_model[0])
        while len(initial_model) < k:
            distances = []
            for c in clients:
                min_dis = 10000
                for i in initial_model:
                    dis = torch.norm(i - c, p=2, dim=0).item()
                    if dis < min_dis:
                        min_dis = dis
                distances.append(min_dis)
            # print(distances)
            max_index = distances.index(max(distances))
            distances[max_index] = 0

            max_index = distances.index(max(distances))
            initial_model.append(clients[max_index])

        num = 1
        indexes2 = [[] for i in range(k)]
        while True:
            clusters = [[] for _ in range(k)]
            indexes = [[] for _ in range(k)]

            for i in range(n_clients):

                distance = []
                for j in range(k):
                    # a = np.sqrt(np.sum(np.square(np.array(clients[i])-np.array(initial_model[j]))))
                    a = torch.norm(clients[i] - initial_model[j], p=2, dim=0).item()
                    distance.append(a)
                id = distance.index(min(distance))
                clusters[id].append(clients[i])
                indexes[id].append(i)

            for i in range(k):
                a = clusters[i][0] * 0.0
                for j in clusters[i]:
                    a += j
                a = torch.div(a, len(clusters[i]))
                initial_model[i] = a

            if (np.array(indexes).shape == np.array(indexes2).shape) and (
                    np.array(indexes) == np.array(indexes2)).all():
                if num % 100 == 0:
                    print("无法收敛，返回")
                    return indexes
                break
            else:
                num = num + 1
                indexes2 = copy.deepcopy(indexes)

        return indexes


    def _distance_matrix(self, n_clients, clients):
        distance = []
        for i in range(n_clients):
            dis = []
            for j in range(n_clients):
                d = torch.norm(torch.tensor(clients[i]) - torch.tensor(clients[j]), p=2, dim=0).item()
                if i == j:
                    d = 1000
                dis.append(d)
            dis[i] = min(dis)
            for c in range(n_clients):
                dis[c] = (max(dis) - dis[c]) / (max(dis) - min(dis))
            distance.append(dis)
        return distance

        # get cluster number by using SVD


    def _svd_dis(self, n_clients, clients):
        a = torch.transpose(torch.tensor(clients), 0, 1)
        u, s, v = torch.svd_lowrank(a, q=n_clients)

        # print(u.shape)
        # print(s)
        # print(v.shape)
        from matplotlib import pyplot as plt
        # plt.pie(s, autopct='%1.1f%%')
        # plt.savefig("./result/picture/a_{}.jpg".format(epoch))
        # plt.show()
        k = 0
        for k in range(len(s)):
            if torch.sum(s[0:k]) / torch.sum(s) >= 0.8:
                break
        logging.info(k)

        return k


    def _client_num_weight(self, client_indexes):
        client_cls_num = []
        if self.args.dataset == 'cifar10':
            class_num = 10
        else:
            class_num = 100
        # class_num=
        sum_cls = {}
        client_weight = []
        if self.args.function == 'feddf_cls_weight':
            logging.info('compute score')
            for i in range(class_num):
                sum_cls[i] = 1
            for client_idx in client_indexes:
                # train data
                local_train_data = copy.deepcopy(self.train_data_local_dict[client_idx])
                # local_train_num = copy.deepcopy(self.train_data_local_num_dict[client_idx])
                label_train = {}
                for i in range(class_num):
                    label_train[i] = 0
                for x, target in local_train_data:
                    for idx in target:
                        label_train[int(idx)] += 1
                        sum_cls[int(idx)] += 1
                client_cls_num.append(label_train)
            for k in client_cls_num:
                weight = []
                for j in range(class_num):
                    weight.append(k[j] / sum_cls[j])
                client_weight.append(torch.tensor(weight))
                #
                # weight = []
                # sum_cls_client=0
                # for j in range(10):
                #     sum_cls_client+=k[j]
                # for j in range(10):
                #     weight.append(k[j] / sum_cls_client)
                # client_weight.append(torch.tensor(weight))

        # logging.info(client_weight[0])
        return client_weight


    def _model_aggregate(self, w_locals):
        training_num = 0
        for idx in range(len(w_locals)):
            (sample_num, averaged_params) = w_locals[idx]
            training_num += sample_num

        (sample_num, averaged_params) = w_locals[0]
        for k in averaged_params.keys():
            for i in range(0, len(w_locals)):
                local_sample_number, local_model_params = w_locals[i]
                w = local_sample_number / training_num
                if i == 0:
                    averaged_params[k] = local_model_params[k] * w
                else:
                    averaged_params[k] += local_model_params[k] * w
        return averaged_params


    def _moe_tta(self, cluster_models):
        # todo 写死需要改
        cluster_num = len(cluster_models.keys())
        cluster_modules=[]
        device = self.device
        for j in cluster_models.keys():
            # todo 这个是参数字典
            init_cluster_model = copy.deepcopy(CNN_embedding())
            local_model_dict = copy.deepcopy(cluster_models[j])

            init_cluster_model.load_state_dict(local_model_dict,strict=False)
            # init_cluster_model = nn.Sequential(*list(init_cluster_model.children())[:-1])
            init_cluster_model.to(device)
            # logging.info(init_cluster_model)
            cluster_modules.append(init_cluster_model)

        # init_cluster_model = copy.deepcopy(self.trainer.get_model())
        # init_cluster_model.load_state_dict(copy.deepcopy(self.trainer.get_model_params()))


        moe_layer=MoeLayer(num_experts_per_tok=2,cnn_embedding=CNN_embedding().to(self.device),experts=cluster_modules,dim=10).to(device)

        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, moe_layer.parameters()), lr=self.args.tta_lr, weight_decay=self.args.tta_wd,
                                     amsgrad=True)
        tta_data_loader = self.train_global
        for k in range(self.args.tta_epochs):
            moe_layer = self._moe_test_training(tta_data_loader, moe_layer, optimizer)
        return moe_layer


    def _moe_test_training(self, tta_data_loader, moe_layer, optimizer):
        # model.eval()
        device = self.device

        cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
        criterion = nn.CrossEntropyLoss().to(device)
        total_loss=0
        for i, (data,targets) in tqdm(enumerate(tta_data_loader)):
            logging.info("\r\ndata[0].shape")
            data[0] = data[0].to(device)
            logging.info(data[0].shape)
            data[1] = data[1].to(device)
            logging.info( data[1].shape)

            targets=targets.to(device)
            logging.info(targets.shape)

            output0 = moe_layer(data[0])
            output1 = moe_layer(data[1])

            # softmax_aggregation_output0 = torch.nn.functional.softmax(output0, dim=1)
            # softmax_aggregation_output1 = torch.nn.functional.softmax(output1, dim=1)
            #
            # # SSL loss: similarity maxmization
            # cos_similarity = cos(softmax_aggregation_output0, softmax_aggregation_output1).mean()
            #
            # softmax_aggregation_output0 = torch.nn.functional.softmax(output0, dim=1)
            # softmax_aggregation_output1 = torch.nn.functional.softmax(output1, dim=1)

            # SSL loss: similarity maxmization
            # cos_similarity = cos(output0, output1).mean()
            #
            # ssl_loss = cos_similarity
            # loss = - ssl_loss

            loss = criterion(output0,targets)

            # ssl_loss = cos_similarity(output0,targets)
            # loss = - ssl_loss

            # entropy
            # loss=torch.mean(self.predictive_entropy(softmax_aggregation_output0))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        logging.info('loss{}'.format(total_loss/len(tta_data_loader)))
        return moe_layer

    def _tta(self, cluster_models):
        # todo 写死需要改
        cluster_num = len(cluster_models.keys())
        device = self.device

        # optimizer = config.init_obj('optimizer', torch.optim, [aggregation_weight])
        # weight_record_list = []
        # performance_record_list = []
        # def record_class_distribution(dl):
        #     ttatargets = []
        #     for i, (data, targerts) in enumerate(dl):
        #         ttatargets.append(targerts)
        #     ttatargets = np.concatenate(ttatargets)
        #     nique_elements, counts_elements = np.unique(
        #         ttatargets, return_counts=True
        #     )
        #     logging.info(
        #         "*******************************ttatime***********************"
        #     )
        #     logging.info(
        #         f"nique_elements: {nique_elements}\n"
        #     )
        #     logging.info(
        #         f"counts_elements: {counts_elements}\n"
        #     )

        # record_class_distribution(tta_data_loader)
        if self.args.test_dir_local:
            weight_records_list={}
            for ids,train_global_ids in self.train_global.items():
                weight_tensor = torch.FloatTensor(cluster_num).fill_(1 / cluster_num).to(device)
                aggregation_weight = torch.nn.Parameter(weight_tensor.requires_grad_())
                # aggregation_weight.data.fill_(1 / cluster_num)
                optimizer = torch.optim.Adam([aggregation_weight], lr=self.args.tta_lr, weight_decay=self.args.tta_wd,
                                             amsgrad=True)
                logging.info("train_global_ids i= {}".format(str(ids)))
                tta_data_loader = train_global_ids
                weight_records = copy.deepcopy(aggregation_weight)
                for k in range(self.args.tta_epochs):
                    weight_records = self._test_training(tta_data_loader, cluster_models, aggregation_weight, optimizer)
                    for weight_record in weight_records:
                        if weight_record < 0.0005:
                            break
                for i, weight_record in enumerate(weight_records):

                    if i in range(len(self.clients_cluster_ids)):
                        logging.info("Aggregation weight: Expert {} is {:.2f}".format(i, weight_record, ))
                        logging.info("client include:{}".format(self.clients_cluster_ids[i]))
                        # wandb.log({"client include:{}": self.clients_cluster_ids[i], "weight_record": weight_record})
                    else:
                        logging.info("Aggregation weight: Expert {} is {:.2f}".format(i, weight_record, ))
                        logging.info("global model")
                        # wandb.log({"client include:{}": "global model", "weight_record": weight_record})
                weight_records_list[ids]=weight_records
            return weight_records_list
        else:
            weight_tensor = torch.FloatTensor(cluster_num).fill_(1 / cluster_num).to(device)
            aggregation_weight = torch.nn.Parameter(weight_tensor.requires_grad_())
            # aggregation_weight.data.fill_(1 / cluster_num)
            optimizer = torch.optim.Adam([aggregation_weight], lr=self.args.tta_lr, weight_decay=self.args.tta_wd,
                                         amsgrad=True)
            tta_data_loader = self.train_global
            weight_records = copy.deepcopy(aggregation_weight)
            for k in range(self.args.tta_epochs):
                weight_records = self._test_training(tta_data_loader, cluster_models, aggregation_weight, optimizer)
                for weight_record in weight_records:
                    if weight_record < 0.0005:
                        break
            for i, weight_record in enumerate(weight_records):

                if i in range(len(self.clients_cluster_ids)):
                    logging.info("Aggregation weight: Expert {} is {:.2f}".format(i, weight_record, ))
                    logging.info("client include:{}".format(self.clients_cluster_ids[i]))
                    wandb.log({"client include:{}": self.clients_cluster_ids[i], "weight_record": weight_record})
                else:
                    logging.info("Aggregation weight: Expert {} is {:.2f}".format(i, weight_record, ))
                    logging.info("global model")
                    wandb.log({"client include:{}": "global model", "weight_record": weight_record})
            return weight_records


    def _test_training(self, tta_data_loader, cluster_models, aggregation_weight, optimizer):
        # model.eval()
        device = self.device
        # losses = AverageMeter('Loss', ':.4e')
        # progress = ProgressMeter(
        #     len(train_data_loader),
        #     [losses])

        cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)

        for i, (data, _) in tqdm(enumerate(tta_data_loader)):
            data[0] = data[0].to(device)
            data[1] = data[1].to(device)

            # import matplotlib.pyplot as plt
            # i = 1
            # for image in data[0]:
            #
            #     plt.subplot(2, 5,i)
            #     image=image.view(1, 28, 28).cpu()
            #     plt.imshow(image.permute(1, 2, 0), cmap='gray')
            #     i+=1
            # plt.show()

            output0_list = []
            output1_list = []
            for j in cluster_models.keys():
                # todo 这个是参数字典
                init_cluster_model = copy.deepcopy(self.trainer.get_model())
                local_model_dict = copy.deepcopy(cluster_models[j])

                init_cluster_model.load_state_dict(local_model_dict)

                init_cluster_model.to(device)
                output0 = init_cluster_model(data[0])
                output1 = init_cluster_model(data[1])
                #
                # output0 = torch.nn.functional.softmax(init_cluster_model(data[0]), dim=1)
                # output1 = torch.nn.functional.softmax(init_cluster_model(data[1]), dim=1)

                output0_list.append(output0)
                output1_list.append(output1)
            # aggregation_softmax = torch.nn.functional.softmax(aggregation_weight, dim=-1)  # softmax for normalization

            aggregation_softmax= torch.nn.functional.relu(aggregation_weight)
            aggregation_softmax = aggregation_softmax/torch.sum(aggregation_softmax)

            aggregation_output0 = torch.zeros_like(output0_list[0])
            aggregation_output1 = torch.zeros_like(output1_list[0])
            for j in range(len(cluster_models)):
                aggregation_output0 += aggregation_softmax[j] * output0_list[j]
                aggregation_output1 += aggregation_softmax[j] * output1_list[j]
            softmax_aggregation_output0 = torch.nn.functional.softmax(aggregation_output0, dim=1)
            softmax_aggregation_output1 = torch.nn.functional.softmax(aggregation_output1, dim=1)

            #todo add 熵损失
            # en_loss=self.predictive_entropy(softmax_aggregation_output0).mean()+self.predictive_entropy(softmax_aggregation_output0).mean()


            # SSL loss: similarity maxmization
            cos_similarity = cos(softmax_aggregation_output0, softmax_aggregation_output1).mean()
            ssl_loss = cos_similarity
            # loss = - ssl_loss +en_loss
            loss = - ssl_loss

            # entropy
            # loss=torch.mean(self.predictive_entropy(softmax_aggregation_output0))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # losses.update(ssl_loss, data[0].shape[0])

        # aggregation_softmax = torch.nn.functional.softmax(aggregation_weight, dim=0).detach().cpu()

        # from sklearn.preprocessing import Normalizer
        # logging.info(aggregation_softmax)
        # todo 正则化方法
        aggregation_weight= torch.nn.functional.relu(aggregation_weight).detach().cpu()
        aggregation_softmax = aggregation_weight/aggregation_weight.sum()
        logging.info(aggregation_softmax)
        # aggregation_softmax =aggregation_softmax
        return aggregation_softmax

    def predictive_entropy(self, prob):
        return -1 * torch.mean(torch.log(prob + 1e-5) * prob, dim=1)


class CNN_embedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d_1 = torch.nn.Conv2d(3, 32, kernel_size=5)
        self.max_pooling = nn.MaxPool2d(2)
        self.conv2d_2 = torch.nn.Conv2d(32, 64, kernel_size=5)
        self.flatten = nn.Flatten()
        self.linear_1 = nn.Linear(1600, 512)
        self.classification_layer = nn.Linear(512, 10 )
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv2d_1(x)
        x = self.relu(x)
        x = self.max_pooling(x)
        x = self.conv2d_2(x)
        x = self.relu(x)
        x = self.max_pooling(x)
        x = self.flatten(x)
        x = self.relu(self.linear_1(x))
        # logging.info(x.shape)
        x = self.classification_layer(x)
        return x

class CNN_embedding_last(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d_1 = torch.nn.Conv2d(3, 32, kernel_size=5)
        self.max_pooling = nn.MaxPool2d(2)
        self.conv2d_2 = torch.nn.Conv2d(32, 64, kernel_size=5)
        self.flatten = nn.Flatten()
        self.linear_1 = nn.Linear(1600, 512)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv2d_1(x)
        x = self.relu(x)
        x = self.max_pooling(x)
        x = self.conv2d_2(x)
        x = self.relu(x)
        x = self.max_pooling(x)
        x = self.flatten(x)
        x = self.relu(self.linear_1(x))
        # logging.info(x.shape)
        return x

class MoeLayer(torch.nn.Module):
    def __init__(self, num_experts_per_tok,cnn_embedding,experts,dim):
        super().__init__()
        # assert len(experts) > 0
        self.num_experts_per_tok=num_experts_per_tok
        self.dim=dim
        self.num_experts=len(experts)
        logging.info(self.num_experts)
        logging.info(self.dim)
        self.cnn_embedding=cnn_embedding
        self.experts = nn.ModuleList(experts)
        for i, expert in enumerate(self.experts):

            for param in expert.parameters():
                param.requires_grad = False

        self.gate = nn.Linear(self.dim, self.num_experts, bias=False)

    def forward(self, inputs):
        # inputs [32,3,32,32]
        inputs_embedding=self.cnn_embedding(inputs)
        # logging.info(inputs_embedding)
        # logging.info(inputs_embedding.shape)
        # inputs_embedding [32,10]
        inputs_squashed = inputs_embedding.view(-1, inputs_embedding.shape[-1])
        gate_logits = self.gate(inputs_squashed)
        # weights, selected_experts = torch.topk(
        #     gate_logits, self.num_experts_per_tok
        # )
        # weights [32,5]
        weights = nn.functional.softmax(
            gate_logits,
            dim=1,
            dtype=torch.float,
        ).type_as(inputs)
        logging.info(weights)
        # logging.info(weights.shape)
        # results = torch.zeros_like(inputs_embedding)
        # expert(inputs[batch_idx]) []
        results = torch.zeros_like(self.experts[0](inputs))
        for i, expert in enumerate(self.experts):
            # batch_idx, nth_expert = torch.where(selected_experts == i)
            # results[batch_idx] += weights[batch_idx, nth_expert, None] * expert(
            #     inputs[batch_idx]
            # )
            # expert(inputs) [32,512]
            # logging.info(weights[:,i].shape)
            # logging.info(weights[:, i].unsqueeze(-1).shape)
            # logging.info(expert(inputs).shape)

            results += weights[:,i].unsqueeze(-1) * expert(inputs)
        # return results.view_as(inputs_embedding)
        return results