"""ONNX Runtime inference using the same tokenizer and BIO decoding as PyTorch."""
import re
import numpy as np
import onnxruntime as ort
from predict_shopping_nlu import TOKEN
from train_shopping_nlu import entities
from predict_shopping_nlu import Predictor

class OnnxPredictor(Predictor):
    def __init__(self, trial, max_length=None):
        super().__init__(trial, max_length)
        path=self.trial/'model.onnx'
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model missing: {path}. Run export_shopping_nlu_onnx.py.")
        self.session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
        self.loaded=True

    def predict(self,text,history):
        tokens=list(TOKEN.finditer(text))
        if not tokens: raise ValueError('Provide a user utterance containing at least one token.')
        batch=self.collator([{'tokens':[token.group() for token in tokens], 'history':history,
                              'intent_id':0,'bio_tags':['O']*len(tokens)}])
        mask=batch.pop('slot_labels')[0].ne(-100).numpy()
        batch.pop('intent_labels')
        inputs={x.name:batch[x.name].numpy().astype(np.int64) if x.name in batch else np.zeros_like(batch['input_ids'].numpy())
                for x in self.session.get_inputs()}
        intent,slots=self.session.run(None,inputs)
        scores=np.exp(intent[0]-intent[0].max());scores/=scores.sum()
        intent_id=int(scores.argmax())
        predicted=slots[0,mask].argmax(-1).tolist()
        extracted=[]
        for start,end,label in sorted(entities(predicted,self.schema['bio_tags'])):
            first,last=tokens[start].start(),tokens[end-1].end()
            extracted.append({'label':label,'text':text[first:last],'start':first,'end':last})
        return {'intent':self.schema['intents'][intent_id],'confidence':float(scores[intent_id]),'spans':extracted}
