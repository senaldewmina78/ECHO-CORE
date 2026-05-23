import torch
import torch.nn as nn
from torch.nn import functional as F
import os
import sys
import time
import threading
import scapy.all as scapy

# --- 🎨 COLORS ---
GREEN, RED, CYAN, RESET = '\033[92m', '\033[91m', '\033[96m', '\033[0m'

# --- ⚙️ SETTINGS ---
batch_size, block_size, n_embd, n_head, n_layer, dropout = 32, 128, 128, 4, 4, 0.2
device = 'cpu'
checkpoint_path = 'echo_brain.pth'
vocab_size = 220

# --- 🛡️ ECHO-NET CONFIG ---
# Dialog 4G Router IP Range: 192.168.8.1/24
TARGET_IP = "192.168.8.1/24"
KNOWN_DEVICES = ["50:BB:B5:77:08:88"]  # උඹේ MAC එක මෙතනට දාගන්න

logo = f"""{CYAN}
 ███████╗ ██████╗██╗  ██╗ ██████╗ 
 ██╔════╝██╔════╝██║  ██║██╔═══██╗
 █████╗  ██║     ███████║██║   ██║
 ██╔══╝  ██║     ██╔══██║██║   ██║
 ███████╗╚██████╗██║  ██║╚██████╔╝
 ╚══════╝ ╚═════╝╚═╝  ╚═╝ ╚═════╝ 
       {RESET}[ ECHO CORE SYSTEM v2.0 ]
       [ NET-WATCH & BRAIN ACTIVE ]
"""

# --- 🧠 VOCABULARY & MODEL ---
chars = sorted(list(
    set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?!:;-_@# \n\r\t\"'()[]{}<>=+-*/%&_$ " + "".join(
        [chr(c) for c in range(0x0D80, 0x0E00)]))))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: ''.join([itos[i] for i in l])


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key, self.query, self.value = nn.Linear(n_embd, head_size, bias=False), nn.Linear(n_embd, head_size,
                                                                                               bias=False), nn.Linear(
            n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        wei = q @ k.transpose(-2, -1) * C ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        return self.dropout(F.softmax(wei, dim=-1)) @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x): return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.ReLU(), nn.Linear(4 * n_embd, n_embd),
                                 nn.Dropout(dropout))

    def forward(self, x): return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)

    def forward(self, x): return x + self.sa(self.ln1(x)) + self.ffwd(self.ln2(x))


class EchoLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f, self.lm_head = nn.LayerNorm(n_embd), nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=device))
        return self.lm_head(self.ln_f(self.blocks(x))), None

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            logits = logits[:, -1, :] / 0.8
            idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# --- 🛰️ ECHO-NET MODULE ---
def run_echo_net():
    while True:
        arp_request = scapy.ARP(pdst=TARGET_IP)
        broadcast = scapy.Ether(dst="ff:ff:ff:ff:ff:ff")
        answered_list = scapy.srp(broadcast / arp_request, timeout=2, verbose=False)[0]
        for element in answered_list:
            if element[1].hwsrc not in KNOWN_DEVICES:
                print(f"\n{RED}🚨 [ECHO-NET] ALERT! Intruder detected: {element[1].psrc} - {element[1].hwsrc}{RESET}")
        time.sleep(30)


# --- 🚀 MAIN ENGINE ---
if __name__ == "__main__":
    os.system('cls' if os.name == 'nt' else 'clear')
    print(logo)

    # Network Monitoring Thread
    net_thread = threading.Thread(target=run_echo_net, daemon=True)
    net_thread.start()

    model = EchoLanguageModel(vocab_size).to(device)
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device)['model_state_dict'])
        print(f"{GREEN}🧠 ECHO Brain Online!{RESET}\n")

    while True:
        u_inp = input(f"👤 Senal: ")
        if u_inp.lower() in ["exit", "bye"]: break
        if not u_inp.strip(): continue

        prompted_input = "User: " + u_inp + "\nECHO:"
        context = torch.tensor([encode(prompted_input)], dtype=torch.long, device=device)
        res = decode(model.generate(context, max_new_tokens=150)[0].tolist())[len(prompted_input):].strip()
        print(f"🧠 ECHO: {res}\n")