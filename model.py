import torch
from torch import nn
from torch.nn import functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# hyperparameters
batch_size = 64
context_size = 256
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
n_embedd = 384
n_head = 6
n_layer = 6
dropout = 0.2
# ------------

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

characters = sorted(list(set(text)))
vocab_s = len(characters)

stoi = {char:i for i, char in enumerate (characters)}
itos = {i:char for i, char in enumerate (characters)}

def encode (s):
    return [stoi[c] for c in s]
def decode (l):
    return ''.join([itos[i] for i in l])

simple_data = encode(text)
data = torch.tensor(simple_data, dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch (split):
    data = train_data if split == 'train' else val_data
    batch_indexes = torch.randint(len(data) - context_size, (batch_size,))
    x = torch.stack([data[i:i+context_size] for i in batch_indexes])
    y = torch.stack([data[1+i:i+context_size+1] for i in batch_indexes])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range (eval_iters):
            X, Y = get_batch (split)
            logits, loss = model (X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embedd, head_size, bias=False)
        self.query = nn.Linear(n_embedd, head_size, bias=False)
        self.value = nn.Linear(n_embedd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(context_size, context_size)))
        self.dropout = nn.Dropout(dropout)


    def forward (self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention (nn.Module):
    def __init__(self, head_num, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range (head_num)])
        self.proj = nn.Linear(head_size * head_num, n_embedd)
        self.dropout = nn.Dropout(dropout)
    def forward (self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embedd):
        super().__init__()
        self.feed = nn.Sequential (
            nn.Linear(n_embedd, 4*n_embedd),
            nn.ReLU(),
            nn.Linear(4*n_embedd, n_embedd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.feed(x)

class Block (nn.Module):
    def __init__(self, n_embedd, n_head):
        super().__init__()
        head_size = n_embedd // n_head
        self.self_attention = MultiHeadAttention (n_head, head_size)
        self.feed_forward = FeedForward (n_embedd)
        self.ln1 = nn.LayerNorm(n_embedd)
        self.ln2 = nn.LayerNorm(n_embedd)

    def forward (self, x):
        x = x + self.self_attention (self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_s, n_embedd)
        self.position_embedding_table = nn.Embedding(context_size, n_embedd)
        self.blocks = nn.Sequential(*[Block(n_embedd, n_head=n_head) for _ in range (n_layer)])
        self.ln_final = nn.LayerNorm(n_embedd)
        self.head_model_layer = nn.Linear(n_embedd, vocab_s)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


    def forward (self, input_index, targets = None):
        B, T = input_index.shape
        token_embeddings = self.token_embedding_table(input_index)
        position_embeddings = self.position_embedding_table (torch.arange(T, device=device))
        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.ln_final(x)
        logits = self.head_model_layer(x)

        if targets is None:
            loss = None

        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss


    def generate (self, input_index, max_new_tokens):
        for _ in range (max_new_tokens):
            input_index_acceptable = input_index[:,-context_size:]
            logits, loss = self(input_index_acceptable)
            logits = logits[:,-1,:]
            probs = F.softmax(logits, dim=-1)
            next_index = torch.multinomial(probs, num_samples = 1)
            input_index = torch.cat((input_index, next_index), dim=1)

        return input_index

model = GPT()
m = model.to(device)
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
#open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))
