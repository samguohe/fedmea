import copy
import logging
import os, signal
import sys
import time
import wandb
import numpy as np
from .message_define import MyMessage
from .utils import transform_tensor_to_list, post_complete_message_to_sweep_process


sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "../../../")))
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "../../../../FedML")))
try:
    from fedml_core.distributed.communication.message import Message
    from fedml_core.distributed.server.server_manager import ServerManager
    from fedml_api.model.cv.pretrain_resnet8_fedet import resnet_model
except ImportError:
    from FedML.fedml_core.distributed.communication.message import Message
    from FedML.fedml_core.distributed.server.server_manager import ServerManager
    from FedML.fedml_api.model.cv.pretrain_resnet8_fedet import resnet_model


class FedAVGServerManager(ServerManager):
    def __init__(self, args, aggregator, comm=None, rank=0, size=0, backend="MPI", is_preprocessed=False, preprocessed_client_lists=None):
        super().__init__(args, comm, rank, size, backend)
        self.args = args
        self.aggregator = aggregator
        self.round_num = args.comm_round
        self.round_idx = 0
        self.is_preprocessed = is_preprocessed
        self.preprocessed_client_lists = preprocessed_client_lists
        self.train_loss_metric={}
        self.test_acc_metric={}
        if self.args.function=='fedet2':
            self.server_model=self.init_sever_model()


    def run(self):
        super().run()

    def init_sever_model(self):
        if self.args.dataset=='cifar100':
            output_dim=100
            return resnet_model(drop_out=False, num_classes=output_dim, block_num=34)
        elif self.args.dataset=='cifar10':
            output_dim = 10
            model=resnet_model(drop_out=False, num_classes=output_dim,block_num=34)
            print(model)
            return model

    def send_init_msg(self):
        # sampling clients
        client_indexes = self.aggregator.client_sampling(self.round_idx, self.args.client_num_in_total,
                                                         self.args.client_num_per_round)
        global_model_params = self.aggregator.get_global_model_params()
        if self.args.is_mobile == 1:
            global_model_params = transform_tensor_to_list(global_model_params)
        for process_id in range(1, self.size):
            self.send_message_init_config(process_id, global_model_params, client_indexes[process_id - 1])

    def register_message_receive_handlers(self):
        self.register_message_receive_handler(MyMessage.MSG_TYPE_C2S_SEND_MODEL_TO_SERVER,
                                              self.handle_message_receive_model_from_client)

    def handle_message_receive_model_from_client(self, msg_params):
        sender_id = msg_params.get(MyMessage.MSG_ARG_KEY_SENDER)
        model_params = msg_params.get(MyMessage.MSG_ARG_KEY_MODEL_PARAMS)
        local_sample_number = msg_params.get(MyMessage.MSG_ARG_KEY_NUM_SAMPLES)
        start_time=time.time()
        self.aggregator.add_local_trained_result(sender_id - 1, model_params, local_sample_number)
        b_all_received = self.aggregator.check_whether_all_receive()
        logging.info("b_all_received = " + str(b_all_received))
        if b_all_received:

            if self.args.disco==True:
                global_model_params = self.aggregator.disco_aggregate(self.round_idx)
            else:
                global_model_params = self.aggregator.aggregate()
            # 在这加内容
            # self.aggregator.save_local_model(self.round_idx)
            if self.args.function=='fedet2':
                server_avg_model_param,global_model_params = self.aggregator.fedet_knowledge_distill(self.server_model,self.round_idx)
                self.server_model.load_state_dict(server_avg_model_param)
            # elif self.args.function == 'fedmea' and self.round_idx != 0:
            #     pass
            elif self.args.function=='fedmea':
                # todo fedmea
                global_model_params = self.aggregator.cluster(self.round_idx)
                # self.server_model.load_state_dict(server_avg_model_param)
            else:
                if self.args.function!='fedavg':
                    global_model_params=self.aggregator.knowledge_distill(self.round_idx)

            end_time = time.time()
            epoch_mins, epoch_secs = self.epoch_time(start_time, end_time)
            logging.info(f'Communication round: {self.round_idx :02} | Time: {epoch_mins}m {epoch_secs}s')
            if self.args.function == 'fedet2':
                test_acc = self.aggregator.test_on_server_for_fedet(self.round_idx,copy.deepcopy(self.server_model))
            elif self.args.function == 'fedmea' and not self.args.test_local and not self.args.moe:
                test_acc=self.aggregator._tta_test_on_all_clients(self.round_idx)
            elif self.args.function == 'fedmea' and not self.args.test_local and self.args.moe:
                test_acc=self.aggregator._tta_moe_test_on_all_clients(self.round_idx)
            else:
                test_acc=self.aggregator.test_on_server_for_all_clients(self.round_idx)
            self.test_acc_metric[self.round_idx] = test_acc
            best = np.array(list(self.test_acc_metric.values())).max()
            stats = {'best_acc': best}
            logging.info(stats)
            wandb.log({"best_acc/Acc": best, "round": self.round_idx})
            # start the next round
            self.round_idx += 1
            if self.round_idx == self.round_num:
                best = np.array(list(self.test_acc_metric.values())).max()
                stats = {'best_acc': best}
                logging.info(stats)
                wandb.log({"best_acc/Acc": best, "round": self.round_idx})
                # post_complete_message_to_sweep_process(self.args)
                self.finish()
                print('here')
                return
            if self.is_preprocessed:
                if self.preprocessed_client_lists is None:
                    # sampling has already been done in data preprocessor
                    client_indexes = [self.round_idx] * self.args.client_num_per_round
                else:
                    client_indexes = self.preprocessed_client_lists[self.round_idx]
            else:
                # sampling clients
                client_indexes = self.aggregator.client_sampling(self.round_idx, self.args.client_num_in_total,
                                                                 self.args.client_num_per_round)
            
            print('indexes of clients: ' + str(client_indexes))
            print("size = %d" % self.size)
            if self.args.is_mobile == 1:
                global_model_params = transform_tensor_to_list(global_model_params)

            if self.args.function=='fedmea' :

                for receiver_id in range(1, self.size):
                    # todo Fedmea怎么对应id
                    client_cluster_idx = self.aggregator.client_cluster_idx[client_indexes[receiver_id - 1]]
                    model_global_idx = self.aggregator.cluster_models[client_cluster_idx]
                    self.send_message_sync_model_to_client(receiver_id, model_global_idx,
                                                           client_indexes[receiver_id - 1])
                    # todo send global model
                    # self.send_message_sync_model_to_client(receiver_id, global_model_params,
                    #                                        client_indexes[receiver_id - 1])
            else:
                for receiver_id in range(1, self.size):
                    self.send_message_sync_model_to_client(receiver_id, self.aggregator.model_dict[client_indexes[receiver_id - 1]],
                                                           client_indexes[receiver_id - 1])

    def send_message_init_config(self, receive_id, global_model_params, client_index):
        message = Message(MyMessage.MSG_TYPE_S2C_INIT_CONFIG, self.get_sender_id(), receive_id)
        message.add_params(MyMessage.MSG_ARG_KEY_MODEL_PARAMS, global_model_params)
        message.add_params(MyMessage.MSG_ARG_KEY_CLIENT_INDEX, str(client_index))
        self.send_message(message)

    def send_message_sync_model_to_client(self, receive_id, global_model_params, client_index):
        logging.info("send_message_sync_model_to_client. receive_id = %d" % receive_id)
        message = Message(MyMessage.MSG_TYPE_S2C_SYNC_MODEL_TO_CLIENT, self.get_sender_id(), receive_id)
        message.add_params(MyMessage.MSG_ARG_KEY_MODEL_PARAMS, global_model_params)
        message.add_params(MyMessage.MSG_ARG_KEY_CLIENT_INDEX, str(client_index))
        self.send_message(message)
    def epoch_time(self,start_time, end_time):
        elapsed_time = end_time - start_time
        elapsed_mins = int(elapsed_time / 60)
        elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
        return elapsed_mins, elapsed_secs