from main_tokenizer import BPETokinizer
tok=BPETokinizer()


tok.load("token_train.json")

with open("train_clean.txt", "r", encoding="utf-8") as f:
    train_text = f.read()

with open("validation.txt", "r", encoding="utf-8") as f:
    validation_text = f.read()
    
    
    
train_ids = tok.encode(train_text)
validation_ids = tok.encode(validation_text)


print(tok.decode(train_ids)==train_text)

print(tok.decode(validation_ids)==validation_text)


print("training",len(train_text))