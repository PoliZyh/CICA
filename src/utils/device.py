import subprocess


def get_freest_device():
    '''
    调用 nvidia-smi 获取显存剩余最大的 GPU ID。
    如果失败或无 GPU，返回 'cpu' (虽然函数名暗示是获取 ID，但配合 Config 逻辑通常返回 ID)
    '''
    try:
        # 执行 nvidia-smi 获取 ID 和 剩余显存
        result = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,nounits,noheader'],
            encoding='utf-8'
        )
        # 解析结果: [(id, memory), ...]
        gpu_info = [line.strip().split(', ') for line in result.strip().split('\n')]
        # 按显存从大到小排序
        gpu_info.sort(key=lambda x: int(x[1]), reverse=True)

        best_gpu_id = gpu_info[0][0]
        print(f"[INFO] Selected GPU {best_gpu_id} with {gpu_info[0][1]} MiB free memory.")
        return best_gpu_id

    except Exception as e:
        print(f"[INFO] Could not create automatic device selection: {str(e)}. Defaulting to GPU 0 or CPU.")
        return "0"  # 默认返回 0


if __name__ == "__main__":
    get_freest_device()