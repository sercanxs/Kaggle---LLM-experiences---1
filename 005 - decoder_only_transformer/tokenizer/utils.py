import psutil
import os

def check_ram() -> None:
    """Print the current process resident memory usage in GiB."""
    process = psutil.Process(os.getpid())
    ram = process.memory_info().rss / (1024 ** 3)
    print(f"RAM Usage: {ram:.2f} GB", flush=True)

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT
