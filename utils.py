import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data


class NewsDataset(data.Dataset):
    def __init__(self, df, vocab, max_len=64):
        self.texts = df['text'].tolist()
        self.labels = df['Class Index'].tolist()
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = self.texts[item]
        label = self.labels[item]
        text = code_text(text, self.vocab, self.max_len)
        tensor_text = torch.tensor(text, dtype=torch.long)
        tensor_label = torch.tensor(label, dtype=torch.long)
        return tensor_text, tensor_label


class NewsBiGRUModel(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, hidden_size):
        super().__init__()
        self.emb = nn.Embedding(num_embeddings, embedding_dim, padding_idx=0)
        self.bi_gru = nn.GRU(
            embedding_dim,
            hidden_size,
            batch_first=True,
            bidirectional=True
        )
        self.layer = nn.Linear(hidden_size * 2, 4)

    def forward(self, x):
        x = self.emb(x)
        out, h_t = self.bi_gru(x)
        h = torch.cat([h_t[0], h_t[1]], dim=1)
        h = self.layer(h)
        return h


def tokenize(s):
    return s.lower().split()


def code_text(text, vocab, max_len=64):
    tokens = tokenize(text)
    tokenize_text = [vocab.get(i, vocab['<unk>']) for i in tokens]
    tokenize_text = tokenize_text[:max_len]
    pad_len = max_len - len(tokenize_text)
    tokenize_text = tokenize_text + [vocab['<pad>']] * pad_len
    return tokenize_text


def evaluate_model(model, data_loader, loss_func, device):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.inference_mode():
        for x_batch, y_batch in data_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = loss_func(logits, y_batch)

            batch_size = y_batch.size(0)

            total_loss += loss.item() * batch_size

            preds = logits.argmax(dim=1)

            correct += (preds == y_batch).sum().item()
            total += batch_size

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y_batch.cpu().tolist())

    mean_loss = total_loss / total
    accuracy = correct / total

    return mean_loss, accuracy, all_preds, all_labels


def load_model(model_path='model.pt', device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = torch.load(model_path, map_location=device)

    vocab = checkpoint['vocab']
    class_names = checkpoint['class_names']
    max_len = checkpoint['max_len']

    model = NewsBiGRUModel(
        checkpoint['num_embeddings'],
        checkpoint['embedding_dim'],
        checkpoint['hidden_size']
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, vocab, class_names, max_len, device


def predict_text(text, model, vocab, class_names, device, max_len=64, round_digits=None):
    model.eval()

    ids = code_text(text, vocab, max_len=max_len)

    x = torch.tensor(ids, dtype=torch.long)
    x = x.unsqueeze(0)
    x = x.to(device)

    with torch.inference_mode():
        logits = model(x)
        probs = F.softmax(logits, dim=1)

    pred_idx = probs.argmax(dim=1).item()
    pred_class = class_names[pred_idx]

    if round_digits is None:
        proba = {
            class_names[i]: probs[0, i].item()
            for i in range(len(class_names))
        }
    else:
        proba = {
            class_names[i]: round(probs[0, i].item(), round_digits)
            for i in range(len(class_names))
        }

    return pred_class, proba


def predict_batch(texts, model, vocab, class_names, device, max_len=64, round_digits=4):
    encoded_texts = [
        code_text(text, vocab, max_len=max_len)
        for text in texts
    ]

    x = torch.tensor(encoded_texts, dtype=torch.long)
    x = x.to(device)

    with torch.inference_mode():
        logits = model(x)
        probs = F.softmax(logits, dim=1)

    pred_indices = probs.argmax(dim=1)

    results = []

    for i, text in enumerate(texts):
        pred_idx = pred_indices[i].item()
        pred_class = class_names[pred_idx]

        proba = {
            class_names[j]: round(probs[i, j].item(), round_digits)
            for j in range(len(class_names))
        }

        results.append({
            'text': text,
            'predicted_class': pred_class,
            'probabilities': proba
        })

    return results
