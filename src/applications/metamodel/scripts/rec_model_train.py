import argparse
parser = argparse.ArgumentParser(description='Argument Parser')
parser.add_argument('--epochs', type=int, default=3000, help='Number of epochs')
parser.add_argument('--n_layers_in', type=int, default=2, help='Number of layers')
parser.add_argument('--latent_dim', type=int, default=1_000, help='Latent dimension')
parser.add_argument('--dropout_lin', type=float, default=0, help='Linear dropout')
parser.add_argument('--dropout_rec', type=float, default=0.2, help='Recurrent dropout')
parser.add_argument('--window_size', type=int, default=-1, help='Window length in steps; <=0 auto-sizes to the full (subsampled) trajectory so it fits in a single window')
parser.add_argument('--subsample_every', type=int, default=2, help='Integer interval at which to subsample cell states')
parser.add_argument('--augment_data', type=int, default=0, help='Integer level at which to augment data (0, 1, 2)')

args = parser.parse_args()

ARCHS = ['lstm', 'rnn', 'mlp_mondal', 'mlp_forecasting'] # 'rnn' or 'lstm'

AUGMENT_DATA = args.augment_data

SINGLE_EXP = True

SUBSAMPLE_EVERY = args.subsample_every

WANDB_LOG = False

SEED = 1

TIMESTEP = 60*SUBSAMPLE_EVERY


# ##### Imports

# In[ ]:


import torch
import numpy as np
import random
import time
import wandb

import pandas as pd
import ast
import matplotlib.pyplot as plt

import platform
import os
import socket


# In[ ]:


if WANDB_LOG:
    wandb.login(key="KEY")
import sys
from pathlib import Path

# This script is expected to live at <PhysiBench>/src/applications/metamodel/scripts/.
# The metamodel dir (one level up) hosts the utils/ and architectures/ packages, so
# add it to sys.path so they can be imported regardless of the current working dir.
METAMODEL_DIR = Path(__file__).resolve().parents[1]
if str(METAMODEL_DIR) not in sys.path:
    sys.path.insert(0, str(METAMODEL_DIR))

# Paths resolve to the PhysiBench project root and can be overridden via env vars.
PROJECT_ROOT = Path(os.environ.get("PHYSIBENCH_ROOT", Path(__file__).resolve().parents[4]))
OUTPUT_ROOT = Path(os.environ.get("METAMODEL_OUTPUT_DIR", PROJECT_ROOT / "output" / "applications" / "metamodel"))

# Per-model data.csv produced by data_exploration.py
GLOBAL_DATA_DIR = str(Path(os.environ.get("METAMODEL_DATASETS_DIR", OUTPUT_ROOT / "datasets")))
# Training experiments output
GLOBAL_OUTPUT_DIR = str(OUTPUT_ROOT / "experiments")

models_list = os.listdir(GLOBAL_DATA_DIR)
# ##### Parameters

for model in models_list:
    # In[ ]:
    DATA_DIR = os.path.join(GLOBAL_DATA_DIR, model)


    # In[ ]:


    data_complete = pd.read_csv(os.path.join(DATA_DIR, "data.csv"))


    MODEL_EXP_DIR = os.path.join(GLOBAL_OUTPUT_DIR, model)
    os.makedirs(MODEL_EXP_DIR, exist_ok=True)
    N = min(2000, len(data_complete))


    # In[ ):


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cpu')
    print(device)


    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)


    # ##### Load Data

    # In[ ]:



    data = data_complete.sample(n=N, random_state=SEED)
    print(data.shape)
    print(data.columns)


    # ##### Prepare Data 

    # In[ ]:


    CELL_STATES_ORDER = ["alive", "apoptotic", "necrotic"]


    INPUT_PARAMS_ORDER = ["treatment_period", "treatment_duration", "TNF_dirichlet_xmin", "TNF_dirichlet_xmax", "TNF_dirichlet_ymin", "TNF_dirichlet_ymax"]

    # Split train and test
    index_input_params = data["index_input_params"].unique()

    train_size = int(0.88 * len(index_input_params))
    idx_train = np.random.choice(index_input_params, size=train_size, replace=False)
    idx_test = np.setdiff1d(index_input_params, idx_train)


    # In[ ]:


    data[CELL_STATES_ORDER] = data[CELL_STATES_ORDER].map(lambda x: np.array(ast.literal_eval(x), dtype=np.float32)[::SUBSAMPLE_EVERY])

    if SINGLE_EXP:
        data = data\
            .groupby("index_input_params")\
            .apply(pd.DataFrame.sample, n=1, random_state=SEED)\
            .reset_index(drop=True).copy()
        

    data_train = data[data["index_input_params"].isin(idx_train)]
    data_test = data[data["index_input_params"].isin(idx_test)]

    print(len(data_train), len(data_test))

    if len(data_train) == 0 or len(data_test) == 0:
        print(f"Skipping model {model}: not enough simulations "
              f"(train={len(data_train)}, test={len(data_test)})")
        continue


    # In[ ]:


    WINDOW_SIZE = args.window_size
    # BATCH_SIZE_TRAIN = 112 if SINGLE_EXP else 900

    BATCH_SIZE_TRAIN = 220
    BATCH_SIZE_TEST = 30

    # INPUT_PARAMS_NORM_FACTOR = np.array([705, 165, 1], dtype=np.float32)
    INPUT_PARAMS_NORM_FACTOR = np.array([1, 1, 1, 1, 1, 1], dtype=np.float32) #data_train[INPUT_PARAMS_ORDER].max().tolist()

    # CELL_STATES_NORM_FACTOR = np.array([230, 105, 110], dtype=np.float32)
    CELL_STATES_NORM_FACTOR =  data_train[CELL_STATES_ORDER].map(max).max().tolist()

    for state in CELL_STATES_ORDER:
        if CELL_STATES_NORM_FACTOR[CELL_STATES_ORDER.index(state)] == 0:
            CELL_STATES_NORM_FACTOR[CELL_STATES_ORDER.index(state)] = 1.0

    print("Input parameters normalization factors:")
    for idx in range(len(INPUT_PARAMS_ORDER)):
        print(f"\t{INPUT_PARAMS_ORDER[idx]}: {INPUT_PARAMS_NORM_FACTOR[idx]}")
    print()
    print("Cell states normalization factors:")
    for idx in range(len(CELL_STATES_ORDER)):
        print(f"\t{CELL_STATES_ORDER[idx]}: {CELL_STATES_NORM_FACTOR[idx]}")


    # In[ ]:


    shuffled_indices = np.arange(len(data_train))
    np.random.shuffle(shuffled_indices)

    # Adapt batch size to the available samples and drop the remainder so the
    # arrays reshape exactly into (n_batches, batch_size, ...) for any dataset size.
    BATCH_SIZE_TRAIN = min(BATCH_SIZE_TRAIN, len(shuffled_indices))
    shuffled_indices = shuffled_indices[:(len(shuffled_indices) // BATCH_SIZE_TRAIN) * BATCH_SIZE_TRAIN]

    input_params_train = np.stack([
        data_train[i].to_numpy(dtype=np.float32) for i in INPUT_PARAMS_ORDER
    ], axis=-1)
    input_params_train /= INPUT_PARAMS_NORM_FACTOR

    input_params_train = input_params_train[shuffled_indices]
    input_params_train = np.reshape(input_params_train, (-1, BATCH_SIZE_TRAIN, input_params_train.shape[-1]))
    print(f"Input params train {input_params_train.shape}")

    cell_states_train = np.stack([
        np.array(data_train[cs].to_list())
        for cs in CELL_STATES_ORDER
    ], axis=-1)
    cell_states_train /= CELL_STATES_NORM_FACTOR

    cell_states_train = cell_states_train[shuffled_indices]
    cell_states_train = np.reshape(
        cell_states_train, (-1, BATCH_SIZE_TRAIN, cell_states_train.shape[-2], cell_states_train.shape[-1])
    )
    print(f"Cell states train {cell_states_train.shape}")


    # In[ ]:


    shuffled_indices = np.arange(len(data_test))
    np.random.shuffle(shuffled_indices)

    # Same dynamic batching as for the training set.
    BATCH_SIZE_TEST = min(BATCH_SIZE_TEST, len(shuffled_indices))
    shuffled_indices = shuffled_indices[:(len(shuffled_indices) // BATCH_SIZE_TEST) * BATCH_SIZE_TEST]

    input_params_test = np.stack([
        data_test[i].to_numpy(dtype=np.float32) for i in INPUT_PARAMS_ORDER
    ], axis=-1)
    input_params_test /= INPUT_PARAMS_NORM_FACTOR

    input_params_test = input_params_test[shuffled_indices]
    input_params_test = np.reshape(input_params_test, (-1, BATCH_SIZE_TEST, input_params_test.shape[-1]))
    print(f"Input params test {input_params_test.shape}")

    cell_states_test = np.stack([
        np.array(data_test[cs].to_list())
        for cs in CELL_STATES_ORDER
    ], axis=-1)
    cell_states_test /= CELL_STATES_NORM_FACTOR

    cell_states_test = cell_states_test[shuffled_indices]
    cell_states_test = np.reshape(
        cell_states_test, (-1, BATCH_SIZE_TEST, cell_states_test.shape[-2], cell_states_test.shape[-1])
    )
    print(f"Cell states test {cell_states_test.shape}")


    # In[ ]:


    N_BATCHES_TRAIN = input_params_train.shape[0]
    N_BATCHES_TEST = input_params_test.shape[0]
    print(f"Number of batches train {N_BATCHES_TRAIN}")
    print(f"Number of batches test {N_BATCHES_TEST}")

    # Auto-size the window to the full (subsampled) trajectory so a single window
    # covers the whole sequence. cell_states_train shape is (n_batches, batch, n_steps, n_states).
    if WINDOW_SIZE <= 0:
        WINDOW_SIZE = max(1, cell_states_train.shape[2] - 1)
        print(f"Auto window size set to {WINDOW_SIZE} (full trajectory)")

    # In[ ]:
    for ARCH in ARCHS:

        match ARCH.lower():
            case 'rnn':
                from utils.datasets import WindowedPredictionDatasetContinuous

                dl_train = torch.utils.data.DataLoader(
                    WindowedPredictionDatasetContinuous(
                        input_params_train, cell_states_train, WINDOW_SIZE
                    ), shuffle=False
                )
                dl_test = torch.utils.data.DataLoader(
                    WindowedPredictionDatasetContinuous(
                        input_params_test, cell_states_test, 2 # WINDOW_SIZE
                    ), shuffle=False
                )
            case 'lstm':
                from utils.datasets import WindowedPredictionDatasetContinuous

                dl_train = torch.utils.data.DataLoader(
                    WindowedPredictionDatasetContinuous(
                        input_params_train, cell_states_train, WINDOW_SIZE
                    ), shuffle=False
                )
                dl_test = torch.utils.data.DataLoader(
                    WindowedPredictionDatasetContinuous(
                        input_params_test, cell_states_test, 2 # WINDOW_SIZE
                    ), shuffle=False
                )
            case 'mlp_forecasting':
                from utils.datasets import MLPForecastingDataset

                dl_train = torch.utils.data.DataLoader(
                    MLPForecastingDataset(
                        input_params_train, cell_states_train
                    ), shuffle=False
                )
                dl_test = torch.utils.data.DataLoader(
                    MLPForecastingDataset(
                        input_params_test, cell_states_test
                    ), shuffle=False
                )
            case 'mlp_mondal':
                from utils.datasets import MLPForecastingDataset

                dl_train = torch.utils.data.DataLoader(
                    MLPForecastingDataset(
                        input_params_train, cell_states_train
                    ), shuffle=False
                )
                dl_test = torch.utils.data.DataLoader(
                    MLPForecastingDataset(
                        input_params_test, cell_states_test
                    ), shuffle=False
                )




        # In[ ]:


        print(f"Window size: {WINDOW_SIZE}")
        print()
        print("Training:")
        print(f"\t{N_BATCHES_TRAIN} batches with {BATCH_SIZE_TRAIN} sequences of {len(dl_train)} windows")
        print("Testing:")
        print(f"\t{N_BATCHES_TEST} batches with {BATCH_SIZE_TEST} sequences of {len(dl_test)} windows")


        # In[ ]:

        match ARCH.lower():
            case 'rnn' | 'lstm':
                for d in dl_train:
                    inp, _, cells, labels = d
                    for i, c, l in zip(inp.squeeze(dim=0), cells.squeeze(dim=0), labels.squeeze(dim=0)):
                        print(i.shape, c.shape, l.shape)
                    # print(inp.squeeze().shape, c.squeeze().shape, l.squeeze().shape)
                    print()


                # In[ ]:


                for d in dl_test:
                    inp, _, cells, labels = d
                    for i, c, l in zip(inp.squeeze(dim=0), cells.squeeze(dim=0), labels.squeeze(dim=0)):
                        print(i.shape, c.shape, l.shape)
                    # print(inp.squeeze().shape, c.squeeze().shape, l.squeeze().shape)
                    print()
            case 'mlp_forecasting' | 'mlp_mondal':
                for d in dl_train:
                    inp, cells = d
                    for i, c in zip(inp.squeeze(dim=0), cells.squeeze(dim=0)):
                        print(i.shape, c.shape)
                    print()

                for d in dl_test:
                    inp, cells = d
                    for i, c in zip(inp.squeeze(dim=0), cells.squeeze(dim=0)):
                        print(i.shape, c.shape)
                    print()


        # ##### Initialize Model

        # In[ ]:

        match ARCH.lower():
            case 'rnn':
                cell_states_dim = len(CELL_STATES_ORDER)
                input_params_dim = len(INPUT_PARAMS_ORDER)
                n_layers_in = args.n_layers_in
                n_layers_out = args.n_layers_in
                n_layers_rec = 1
                latent_dim = args.latent_dim
                dropout_linear = args.dropout_lin
                dropout_rec = args.dropout_rec
                optimizer_name = 'rmsprop' # 'adam' or 'rmsprop'
                nonlinearity = 'relu' if ARCH.lower()=='rnn' else 'tanh'
            case 'lstm':
                cell_states_dim = len(CELL_STATES_ORDER)
                input_params_dim = len(INPUT_PARAMS_ORDER)
                n_layers_in = args.n_layers_in
                n_layers_out = args.n_layers_in
                n_layers_rec = 1
                latent_dim = args.latent_dim
                dropout_linear = args.dropout_lin
                dropout_rec = args.dropout_rec
                optimizer_name = 'rmsprop' # 'adam' or 'rmsprop'
                nonlinearity = 'relu' if ARCH.lower()=='rnn' else 'tanh'
            case 'mlp_forecasting':
                cell_states_dim = len(CELL_STATES_ORDER)
                input_params_dim = len(INPUT_PARAMS_ORDER)
                n_layers_in = args.n_layers_in
                latent_dim = args.latent_dim
                dropout_linear = args.dropout_lin
                optimizer_name = 'rmsprop' # 'adam' or 'rmsprop'
                nonlinearity = 'relu'
            case 'mlp_mondal':
                cell_states_dim = len(CELL_STATES_ORDER)
                input_params_dim = len(INPUT_PARAMS_ORDER)
                dropout_linear = args.dropout_lin
                optimizer_name = 'rmsprop' # 'adam' or 'rmsprop'

        LEARNING_RATE = 1e-6 if SINGLE_EXP else 1e-6
        lr_reduction_factor = 0.1
        lr_scheduler_patience = 25
        lr_scheduler_threshold = 1e-4
        weights_regularization = 0.0

        EPOCHS = args.epochs

        SAVE_EVERY = 1_500

        CLIP_VALUE = 1.


        # In[ ]:


        MODEL_NAME = f'{ARCH.upper()}'

        print(MODEL_NAME)


        # In[ ]:


        match ARCH.lower():
            case 'rnn':
                from architectures.rnn import RNN
                model = RNN(
                    cell_states_dim, input_params_dim,
                    latent_dim = latent_dim,
                    n_layers_in = n_layers_in,
                    n_layers_out = n_layers_out,
                    n_layers_rnn = n_layers_rec,
                    dropout_linear = dropout_linear,
                    dropout_rnn = dropout_rec,
                    nonlinearity = nonlinearity,
                ).to(device)
            case 'lstm':
                from architectures.lstm import LSTM
                model = LSTM(
                    cell_states_dim, input_params_dim,
                    latent_dim = latent_dim,
                    n_layers_in = n_layers_in,
                    n_layers_out = n_layers_out,
                    n_layers_lstm = n_layers_rec,
                    dropout_linear = dropout_linear,
                    dropout_lstm = dropout_rec,
                ).to(device)
            case 'mlp_forecasting':
                from architectures.mlp_forecasting import MLP_FORECASTING
                model = MLP_FORECASTING(
                    input_features = input_params_dim + cell_states_dim,
                    layers = [latent_dim]*n_layers_in + [cell_states_dim * cell_states_train.shape[2]],
                    activation = torch.nn.ReLU(),
                    linear_output = True,
                    output_activation = None,
                    use_batchnorm = False,
                    dropout_rate = dropout_linear,
                ).to(device)
            case 'mlp_mondal':
                import json, os
                with open(os.path.join(str(METAMODEL_DIR), "architectures", "output_dimensions_aggregate.json"), "w") as f:
                    json.dump({"Sequence": {"begin_idx": 0, "end_idx": int(cell_states_train.shape[2] * cell_states_dim), "loss_multiplier": 1}}, f)
                from architectures.mlp_mondal import MLP
                model = MLP(
                    dropout_prob = dropout_linear,
                    num_inputs = input_params_dim + cell_states_dim,
                ).to(device)
            case _:
                raise ValueError(f"Unknown architecture {ARCH}")


        # In[ ]:


        ARCH_EXP_DIR = os.path.join(MODEL_EXP_DIR, MODEL_NAME)
        print(ARCH_EXP_DIR)
        os.makedirs(ARCH_EXP_DIR, exist_ok=True)


        # In[ ]:


        for name, p in model.named_parameters():
            print(f"{name}, shape {p.shape}, requires grad {p.requires_grad}")


        # In[ ]:


        loss_fn = torch.nn.MSELoss(reduce=False)
        loss_l1 = torch.nn.L1Loss()

        if optimizer_name.lower() == 'rmsprop':
            optimizer = torch.optim.RMSprop(
                model.parameters(),
                lr=LEARNING_RATE, weight_decay=weights_regularization
            )
        elif optimizer_name.lower() == 'adam':
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=LEARNING_RATE, weight_decay=weights_regularization
            )
        else:
            raise ValueError(f"Unknown optimizer {optimizer_name}")


        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=lr_reduction_factor,
            patience=lr_scheduler_patience,
            threshold=lr_scheduler_threshold
        )


        # ##### Train Model

        # In[ ]:


        if WANDB_LOG:
            wandb.init(
                project=f"metamodel_final",
                config={
                    "architecture": ARCH.upper(),
                    "dataset": "radius",
                    "subsample_every": SUBSAMPLE_EVERY,
                    "single_exp": SINGLE_EXP,
                    "loss": loss_fn.__class__.__name__,
                    "optimizer": optimizer.__class__.__name__,
                    "cell_states_dim": cell_states_dim,
                    "input_params_dim": input_params_dim,
                    "latent_dim": latent_dim,
                    "n_layers_in": n_layers_in,
                    "n_layers_out": n_layers_out,
                    "n_layers_rec": n_layers_rec,
                    "dropout_linear": dropout_linear,
                    "dropout_rec": dropout_rec,
                    "nonlinearity": nonlinearity,
                    "learning_rate": LEARNING_RATE,
                    "lr_reduction_factor": lr_reduction_factor,
                    "lr_scheduler_patience": lr_scheduler_patience,
                    "lr_scheduler_threshold": lr_scheduler_threshold,
                    "weights_regularization": weights_regularization,
                    "batch_size": BATCH_SIZE_TRAIN,
                    "window_size": WINDOW_SIZE,
                    "n_batches_train": N_BATCHES_TRAIN,
                    "n_batches_test": N_BATCHES_TEST,
                    "epochs": EPOCHS,
                    "clip_gradient": CLIP_VALUE,
                }
            )


        # In[ ]:


        loss_dir = os.path.join(ARCH_EXP_DIR, "loss")
        l1_trend_dir = os.path.join(ARCH_EXP_DIR, "l1_trend")
        ncells_trend_dir = os.path.join(ARCH_EXP_DIR, "ncells_trend")
        examples_dir = os.path.join(ARCH_EXP_DIR, "examples")

        os.makedirs(loss_dir, exist_ok=True)
        os.makedirs(l1_trend_dir, exist_ok=True)
        os.makedirs(ncells_trend_dir, exist_ok=True)
        os.makedirs(examples_dir, exist_ok=True)


        # In[ ]:


        from utils.training import train_epoch_bptt, test_epoch_bptt, train_epoch_mlp, test_epoch_mlp, train_epoch_mondal, test_epoch_mondal
        from utils.plots import plot_loss, plot_l1loss_trend, plot_ncells_rel_trend
        from utils.metrics import cell_states_abserr

        avg_loss_list = []
        avg_vloss_list = []

        avg_epoch_time = 0
        avg_val_time = 0

        # with torch.profiler.profile(
        #     activities=[
        #         torch.profiler.ProfilerActivity.CPU,
        #         torch.profiler.ProfilerActivity.CUDA,
        #     ],
        #     # record_shapes=False,
        #     profile_memory=True,
        # ) as prof:
        for epoch in range(EPOCHS):
            start = time.time()

            # Make sure gradient tracking is on, and do a pass over the data
            match ARCH.lower():
                case 'rnn' | 'lstm':
                    
                    model.train()
                    avg_loss = train_epoch_bptt(
                        model,
                        optimizer=optimizer,
                        loss_fn=loss_fn,
                        device=device,
                        dataloader=dl_train,
                        n_batches=N_BATCHES_TRAIN,
                        clip_value=CLIP_VALUE,
                    )
                    
                    # We don't need gradients on to do reporting
                    start_val = time.time()
                    model.eval()
                    avg_vloss, input_params_trend, _, cell_states_trend, cell_states_pred =\
                        test_epoch_bptt(
                            model,
                            loss_fn=loss_fn,
                            device=device,
                            dataloader=dl_test,
                            n_batches=N_BATCHES_TEST,
                        )
                    end_val = time.time()
                    lr_scheduler.step(avg_vloss)

                    avg_loss_list.append(avg_loss)
                    avg_vloss_list.append(avg_vloss)
                case 'mlp_forecasting':
                    model.train()
                    avg_loss = train_epoch_mlp(
                        model,
                        optimizer=optimizer,
                        loss_fn=loss_fn,
                        device=device,
                        dataloader=dl_train,
                        clip_value=CLIP_VALUE,
                    )

                    start_val = time.time()
                    model.eval()
                    avg_vloss, input_params_trend, cell_states_trend, cell_states_pred =\
                        test_epoch_mlp(
                            model,
                            loss_fn=loss_fn,
                            device=device,
                            dataloader=dl_test,
                        )
                    end_val = time.time()
                    lr_scheduler.step(avg_vloss)

                    avg_loss_list.append(avg_loss)
                    avg_vloss_list.append(avg_vloss)

                case 'mlp_mondal':
                    model.train()
                    avg_loss = train_epoch_mondal(
                        model,
                        optimizer=optimizer,
                        loss_fn=loss_fn,
                        device=device,
                        dataloader=dl_train,
                        clip_value=CLIP_VALUE,
                    )

                    start_val = time.time()
                    model.eval()
                    avg_vloss, input_params_trend, cell_states_trend, cell_states_pred =\
                        test_epoch_mondal(
                            model,
                            loss_fn=loss_fn,
                            device=device,
                            dataloader=dl_test,
                        )
                    end_val = time.time()
                    lr_scheduler.step(avg_vloss)

                    avg_loss_list.append(avg_loss)
                    avg_vloss_list.append(avg_vloss)

            abserr_dict = cell_states_abserr(
                cell_states_trend,
                cell_states_pred,
                CELL_STATES_ORDER,
                CELL_STATES_NORM_FACTOR
            )
            
            abserr_dict['loss/l1_start'] = sum([abserr_dict[f"{cs}/abserr_start"] for cs in CELL_STATES_ORDER])
            abserr_dict['loss/l1_mid'] = sum([abserr_dict[f"{cs}/abserr_mid"] for cs in CELL_STATES_ORDER])
            abserr_dict['loss/l1_end'] = sum([abserr_dict[f"{cs}/abserr_end"] for cs in CELL_STATES_ORDER])

            if WANDB_LOG:
                wandb.log({
                    **{
                        "loss/train": avg_loss,
                        "loss/valid": avg_vloss,
                    },
                    **abserr_dict
                })
            
            if (epoch+1)%SAVE_EVERY==0:
                print("Saving model...")
                torch.save(
                    model,
                    os.path.join(ARCH_EXP_DIR, f"{ARCH.lower()}_epoch{epoch+1:03d}.pth")
                )
                plot_loss(
                    avg_loss_list,
                    avg_vloss_list,
                    'MSE Loss',
                    loss_dir,
                    f'loss_epoch{epoch+1:03d}.png'
                )
                plot_l1loss_trend(
                    cell_states_trend,
                    cell_states_pred,
                    CELL_STATES_ORDER,
                    CELL_STATES_NORM_FACTOR,
                    TIMESTEP,
                    l1_trend_dir,
                    f'l1loss_trend_epoch{epoch+1:03d}.png'
                )
                plot_ncells_rel_trend(
                    cell_states_trend,
                    cell_states_pred,
                    CELL_STATES_NORM_FACTOR,
                    TIMESTEP,
                    ncells_trend_dir,
                    f'ncells_rel_trend_epoch{epoch+1:03d}.png'
                )

            end = time.time()
            deltat = end-start
            avg_epoch_time += deltat

            deltat_val = end_val - start_val
            avg_val_time += deltat_val

            if (epoch+1)%200 == 0:
                print(f'EPOCH {epoch+1}:')
                print(f'LOSS train {avg_loss} valid {avg_vloss}')
                print(f"{avg_epoch_time/(epoch+1)} avg seconds per epoch")
                print(f"{avg_val_time/(epoch+1)} avg seconds per validation")
                print(flush=True)

        if WANDB_LOG:
            wandb.finish()

        # profiler_table = prof.key_averages().table(row_limit=-1)
        # print(profiler_table)
        # print(f"\ntime.time average epoch time: {avg_epoch_time/EPOCHS} s\n")

        # with open(os.path.join(EXP_DIR, 'profiler.txt'), 'w') as f:
        #     f.write(profiler_table)
        #     f.write(f"\n\ntime.time average epoch time: {avg_epoch_time/EPOCHS} s\ntime.time total time: {avg_epoch_time} s\n")

        # In[ ]:


        # plot sample experiments and model predictions
        from utils.plots import plot_sample_experiments

        model.eval()
        match ARCH.lower():
            case 'rnn' | 'lstm':
                _, input_params_trend, _, cell_states_trend, cell_states_pred = \
                    test_epoch_bptt(
                        model,
                        loss_fn=loss_fn,
                        device=device,
                        dataloader=dl_test,
                        n_batches=N_BATCHES_TEST,
                    )
            case 'mlp_forecasting':
                _, input_params_trend, cell_states_trend, cell_states_pred = \
                    test_epoch_mlp(
                        model,
                        loss_fn=loss_fn,
                        device=device,
                        dataloader=dl_test,
                    )
            case 'mlp_mondal':
                _, input_params_trend, cell_states_trend, cell_states_pred = \
                    test_epoch_mondal(
                        model,
                        loss_fn=loss_fn,
                        device=device,
                        dataloader=dl_test,
                    )
            case _:
                raise ValueError(f"Unknown architecture {ARCH}")

        plot_sample_experiments(
            input_params_trend,
            INPUT_PARAMS_ORDER,
            INPUT_PARAMS_NORM_FACTOR,
            cell_states_trend,
            cell_states_pred,
            CELL_STATES_ORDER,
            CELL_STATES_NORM_FACTOR,
            min(5, N_BATCHES_TEST),
            9,
            TIMESTEP,
            examples_dir,
            filename=f'exp',
        )

        EXP_DIR = GLOBAL_OUTPUT_DIR


        # In[ ]:
