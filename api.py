from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from utils import load_model, predict_text, predict_batch


model, vocab, class_names, max_len, device = load_model('model.pt')

appl = FastAPI(title='AG News Topic Classifier')
app = appl


class PredictRequest(BaseModel):
    text: str


class PredictBatchRequest(BaseModel):
    texts: list[str]


@appl.get('/health')
def health_check():
    return {'status': 'ok'}


@appl.get('/classes')
def get_classes():
    return {'classes': class_names}


@appl.post('/predict')
def predict(request: PredictRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail='Text must not be empty')

    pred_class, proba = predict_text(
        request.text,
        model,
        vocab,
        class_names,
        device,
        max_len=max_len,
        round_digits=4
    )

    return {
        'text': request.text,
        'predicted_class': pred_class,
        'probabilities': proba
    }


@appl.post('/predict_batch')
def predict_batch_endpoint(request: PredictBatchRequest):
    if len(request.texts) == 0:
        raise HTTPException(status_code=400, detail='Texts list must not be empty')

    if any(not text.strip() for text in request.texts):
        raise HTTPException(status_code=400, detail='All texts must be non-empty')

    results = predict_batch(
        request.texts,
        model,
        vocab,
        class_names,
        device,
        max_len=max_len,
        round_digits=4
    )

    return {
        'count': len(results),
        'results': results
    }
