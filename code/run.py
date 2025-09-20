import subprocess

if __name__ == '__main__':
    experiments = [
        ("small_convnet", False),
        ("big_convnet", False),
        ("resnet32_a", False),
        ("big_convnet", True)
    ]

    for model_name, augmented in experiments:
        cmd = ["python", "-m", "hw2.main", "--model_name", model_name]
        if augmented:
            cmd.append("--augmented")
        
        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd)