from collections import Counter

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from utils import NewsDataset, NewsBiGRUModel, tokenize, evaluate_model, predict_text


train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')
train_df['Class Index'] = train_df['Class Index'] - 1
train_df['text'] = train_df['Title'] + ' ' + train_df['Description']
test_df['Class Index'] = test_df['Class Index'] - 1
test_df['text'] = test_df['Title'] + ' ' + test_df['Description']

counter = Counter()
for text in train_df['text']:
    counter.update(tokenize(text))

vocab = {
    '<pad>': 0,
    '<unk>': 1
}

max_size = 30000
min_freq = 2
for word, count in counter.most_common(max_size):
    if count >= min_freq:
        vocab[word] = len(vocab)

max_len = 64
class_names = ['World', 'Sports', 'Business', 'Sci/Tech']

d_train = NewsDataset(train_df, vocab, max_len=max_len)
train_data = data.DataLoader(d_train, batch_size=128, shuffle=True)

num_embeddings = len(vocab)
embedding_dim = 64
hidden_size = 64

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = NewsBiGRUModel(num_embeddings, embedding_dim, hidden_size)
opt = optim.Adam(params=model.parameters(), lr=0.001, weight_decay=0.0001)
loss_func = nn.CrossEntropyLoss()

epochs = 5
model = model.to(device)

for i in range(epochs):
    mean_loss = 0
    model.train()
    correct = 0
    total = 0

    for x_train, y_train in train_data:
        x_train = x_train.to(device)
        y_train = y_train.to(device)

        predict = model(x_train)
        correct += (predict.argmax(dim=1) == y_train).sum().item()
        total += y_train.size(0)

        loss = loss_func(predict, y_train)

        opt.zero_grad()
        loss.backward()
        opt.step()

        mean_loss += loss.item()

    mean_loss /= len(train_data)
    print(f'Epoch {i + 1}, loss: {mean_loss:.4f}, accuracy: {(correct / total):.4f}')


d_test = NewsDataset(test_df, vocab, max_len=max_len)
test_data = data.DataLoader(d_test, batch_size=64, shuffle=False)

test_loss, test_acc, test_preds, test_labels = evaluate_model(model, test_data, loss_func, device)
conf_matrix = confusion_matrix(test_labels, test_preds)
print(conf_matrix)

report = classification_report(test_labels, test_preds, target_names=class_names)
print(report)

print(f'test loss: {test_loss:.4f}')
print(f'test accuracy: {test_acc:.4f}')

checkpoint = {
    'model_state_dict': model.state_dict(),
    'vocab': vocab,
    'num_embeddings': num_embeddings,
    'embedding_dim': embedding_dim,
    'hidden_size': hidden_size,
    'max_len': max_len,
    'class_names': class_names
}

torch.save(checkpoint, 'model.pt')

text = 'Apple releases new iPhone with advanced artificial intelligence features'
pred_class, probabilities = predict_text(text, model, vocab, class_names, device, max_len=max_len)

print(pred_class)
print(probabilities)
