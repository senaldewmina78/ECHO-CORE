import torch
import torch.nn as nn
from torch.nn import functional as F
import os
import time

# --- ⚙️ UPGRADED HYPERPARAMETERS (Knowledge Optimized) ---
batch_size = 32
block_size = 128  # Knowledge/Context එක 128යි
max_iters = 130000
learning_rate = 3e-4
device = 'cpu'

# 🧠 MODEL DEPTH (නියුරෝන ධාරිතාවය වැඩි කරලා තියෙන්නේ)
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.2
checkpoint_path = 'echo_brain.pth'
data_file = 'training_data.txt'
# -----------------------------------------------------------------

# --- 🎨 COLORS ---
GREEN, RED, CYAN, YELLOW, RESET = '\033[92m', '\033[91m', '\033[96m', '\033[93m', '\033[0m'

# --- Fixed Vocab ---
printable_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?!:;-_@# \n\r\t\"'()[]{}<>=+-*/%&_$ "
sinhala_chars = "".join([chr(c) for c in range(0x0D80, 0x0DFF)])
chars = sorted(list(set(printable_chars + sinhala_chars)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: ''.join([itos[i] for i in l])


# --- 🏗️ MODEL ARCHITECTURE ---
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout),
        )

    def forward(self, x): return self.net(x)


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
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
        logits = self.lm_head(self.ln_f(self.blocks(x)))
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1)) if targets is not None else None
        return logits, loss


# --- START TRAINING ENGINE ---
if __name__ == "__main__":
    print("🔄 ECHO Train Engine: දත්ත කියවමින් පවතිනවා...")
    if not os.path.exists(data_file):
        print("❌ training_data.txt එක නැහැ බං!")
        exit()

    with open(data_file, 'r', encoding='utf-8') as f:
        text_data = f.read()

    train_data = torch.tensor(encode(text_data), dtype=torch.long)

    # මොඩල් එක සාමාන්‍ය ක්‍රමයට ලෝඩ් කිරීම (No torch.compile to avoid cl.exe error)
    model = EchoLanguageModel(vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    start_step = 0
    if os.path.exists(checkpoint_path):
        try:
            cp = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(cp['model_state_dict'])
            start_step = cp.get('iter', 0)
            if start_step >= max_iters: start_step = 0
            print(f"{GREEN}🔄 [RESUMING] කලින් නැවතුණු Step {start_step} ඉඳන්ම වැඩේ පටන් ගන්නවා!{RESET}")
        except:
            print("⚠️ පරණ චෙක්පොයින්ට් එක කියවන්න බැහැ. මුල ඉඳන්ම යනවා.")

    print(f"🚀 ට්‍රේනින් එක සාර්ථකව ආරම්භ වුණා... (Target: {max_iters} Steps)")

    start_time = time.time()

    for step in range(start_step, max_iters):

        # --- 🥶 CHAT-FRIENDLY COOLING LOGIC ---
        # ෆෝන් එකෙන් චැට් කරද්දී ලැප් එක කූල් එකේ තියන්න හැම Step 100කටම තත්පර 20ක් නිවෙන්න දෙනවා
        if step > start_step and step % 500 == 0:
            print(f"\n🥶 {CYAN}[COOLING DOWN] CPU එක නිවෙන්න තත්පර 15ක විවේකයක්...{RESET}")
            time.sleep(100)
            start_time = time.time()

        # දත්ත වේගයෙන් Batch කිරීම
        ix = torch.randint(len(train_data) - block_size, (batch_size,))
        xb = torch.stack([train_data[i:i + block_size] for i in ix]).to(device)
        yb = torch.stack([train_data[i + 1:i + block_size + 1] for i in ix]).to(device)

        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # හැම ස්ටෙප් 100 කටම Loss එක පෙන්වීම
        if step % 100 == 0:
            steps_per_sec = 100 / (time.time() - start_time) if step > start_step else 0
            print(f"   Step {step:5} / {max_iters} | Loss: {loss.item():.4f} | Speed: {steps_per_sec:.2f} step/s")
            start_time = time.time()

        # --- 💾 හැම ස්ටෙප් 1000 කටම ඔටෝ සේව් ---
        if step > 0 and step % 1000 == 0:
            torch.save({
                'model_state_dict': model.state_dict(),
                'iter': step
            }, checkpoint_path)
            print(f"💾 {GREEN}[AUTO-SAVE] Progress saved at step {step} | Loss: {loss.item():.4f}{RESET}")

    torch.save({'model_state_dict': model.state_dict(), 'iter': max_iters}, checkpoint_path)
    print(f"\n💾 {GREEN}සාර්ථකයි! ස්ටෙප්ස් 30,000 නිමයි. අලුත් echo_brain.pth එක සේව් වුණා.{RESET}")