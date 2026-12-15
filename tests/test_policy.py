import pytest

from tools.policy import classify


@pytest.mark.parametrize("cmd", [
    "ps aux --sort=-%mem", "df -h", "du -sh ~/llm-data", "ls -la ~/.cache", "free -g", "nvidia-smi",
    "nvidia-smi --query-gpu=temperature.gpu --format=csv", "systemctl --user status llm-gpu-server",
    "journalctl --user -u llm-chat-bot -n 50", "docker ps -a", "docker system df", "docker stats --no-stream",
])
def test_read_only(cmd):
    assert classify(cmd) == "read"


@pytest.mark.parametrize("cmd", [
    "rm -rf ~/.cache/pip", "rm -rf ~/.cache/huggingface/hub", "pip cache purge", "docker image prune -f",
    "docker builder prune -f", "systemctl --user restart llm-gpu-worker", "systemctl --user start llm-cpu-server.service",
])
def test_low_risk(cmd):
    assert classify(cmd) == "low"


@pytest.mark.parametrize("cmd", [
    "rm -rf ~/.cache", "rm -rf ~/.cache/../llm-data", "rm -rf ~/.cache/x ~/Documents", "rm -rf ~/llm-data/jobs",
    "rm -rf ~/.cache/pip; rm -rf ~", "ps aux | xargs kill", "ls > ~/.bashrc", "du $(rm -rf ~)", "ls `id`",
    "docker image prune -a -f", "docker rm -f tuwunel", "systemctl --user stop llm-chat-bot",
    "systemctl --user restart tuwunel", "systemctl restart ssh", "nvidia-smi -pl 300", "journalctl --user --vacuum-size=1M",
    "kill 1234", "python test.py", "sudo ls", "find ~ -delete", "cat ~/llm-data/matrix/accounts.json", "", "'unclosed",
])
def test_everything_else_asks(cmd):
    assert classify(cmd) == "ask"


@pytest.mark.parametrize("cmd", [
    'find /home/pi -name "solution.py" 2>/dev/null', "find ~ -size +1G", "find ~ -name '*.log' | wc -l",
    "ps aux --sort=-%mem | head -20", "du -sh ~/* 2>/dev/null | sort -h | tail -5", "ls -la ~/Downloads | grep pdf",
])
def test_read_only_find_and_pipelines(cmd):
    assert classify(cmd) == "read"


@pytest.mark.parametrize("cmd", [
    "find ~ -name '*.tmp' -delete", "find ~ -exec rm {} +", "find ~ | xargs rm", "ps | sort -o ~/.bashrc",
    "ls || rm x", "grep secret ~/llm-data/matrix/accounts.json", "find ~ 2>/dev/null > list.txt",
])
def test_unsafe_find_and_pipelines_ask(cmd):
    assert classify(cmd) == "ask"
