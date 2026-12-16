start_marker = "START OF THE PROJECT GUTENBERG EBOOK"
end_marker = "END OF THE PROJECT GUTENBERG EBOOK"


with open(r"data\raw\training.txt","r") as f:
    data=f.read()
    
    start=data.find(start_marker)
    end=data.find(end_marker)
    
    start_Content=data.find("\n",start)+1
    end_Content=data.rfind("\n",0,end)
    
    
    clean_data=data[start_Content:end_Content].strip()
    
    print("LEn of cleadn",len(clean_data))
    
    print(f"total: {len(data)}")
    print(f'start: {start}')
    print(f'end: {end}')
    

with open(r"data\processed\training_clean.txt","w") as f:
    f.write(clean_data)
    
with open(r"data\processed\training_clean.txt","r") as f:
    data=f.read()
    
    split_index=int(len(data)*0.9)
    
    train_data=data[:split_index]
    validation_data=data[split_index:]

with open(r"data\splits\train_clean.txt","w") as f:
    f.write(train_data)
    
with open(r"data\splits\validation.txt","w") as f:
    f.write(validation_data)    
    
    
print("Total characters:", len(data))
print("Training characters:", len(train_data))
print("Validation characters:", len(validation_data))

print("Training percentage:",
      len(train_data) / len(data) * 100)

print("Validation percentage:",
      len(validation_data) / len(data) * 100)

assert len(train_data) + len(validation_data) == len(data) 