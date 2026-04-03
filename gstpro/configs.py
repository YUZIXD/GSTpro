import os
import json

DEFAULT_CONFIGS = {
    'in_size': 200,
    'hid_size': 64,
    'out_size': 200,
    'dropout': 0.4,
    'num_epochs': 2000,
    'device': 'cuda:2',
    'lr_scheduler': False,
    'learning_rate': 5e-3,
    'patience': 100,
    "seed": 1234,
    "recon_x_cf": 1,
    "cont_cf": 1,
    "extra_loss_cf": 5,
    "drop_feat_ratio": 0.2,
    "drop_edge_ratio": 0.4
}

HOME_PATH = '~/GSTpro_analysis/results/'
LOG_DIR = '~/GSTpro_analysis/results/logs/'

def get_specific_configs(dataset_name='Dataset1', model_name='GSTpro', expe_name='default'):
    configs_spec = {
        'dataset_name': dataset_name,
        'model_name': model_name,
        'expe_name': expe_name,
    }

    all_cfs_dataset = load_json('dataset.json')
    if dataset_name in all_cfs_dataset:
        configs_spec.update(all_cfs_dataset[dataset_name])
    else:
        raise ValueError(f"Dataset {dataset_name} not found in predefined datasets.")

    home_path = os.path.join(HOME_PATH, configs_spec['data_name'], '-'.join([model_name, expe_name]), '')
    configs_spec['home_path'] = home_path
    os.makedirs(home_path, exist_ok=True)

    return configs_spec

def load_json(file_name='config.json'):
    """
    加载指定 JSON 配置文件并返回其内容的字典表示。

    Args:
        file_name (str): JSON 配置文件的名称。

    Returns:
        dict: JSON 文件的内容，作为 Python 字典。

    Raises:
        FileNotFoundError: 如果文件不存在。
        json.JSONDecodeError: 如果文件内容不是有效的 JSON 格式。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))

    json_file_path = os.path.join(current_dir, file_name)

    if not os.path.exists(json_file_path):
        raise FileNotFoundError(f"Error: JSON config file not found at: {json_file_path}")

    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"Error decoding JSON from {json_file_path}: {e}", e.doc, e.pos)
    except Exception as e:
        raise Exception(f"An unexpected error occurred while loading {json_file_path}: {e}")
