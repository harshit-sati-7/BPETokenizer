# Transformer Fundamentals




# A short Note to all

These are my initial learning notes, written from memory after my first introduction to Transformer architecture. They may contain incomplete explanations or technical inaccuracies. I intend to refine and expand them as I develop a deeper understanding through mathematical study and practical implementation.

Date: 17 December 2026


What are Transformers?

Transfromers are the architecture that helps to process the tokens and predict the next tokens by featuring out how they will connect to each other .

!! Transformer learns pattern from the training data , uses attention and oter neural network like FNN to process context and produces the logits representing the scores for next tokens.

## 1. Context Window

Context window is the maximum size of tokens that a llm or a chat modal can process and take at a time . It depends on the llm and the language in which tokens were extracted like english language will have less token size so more tokens can be fit as llm is familiar with token but as other language it may include fewer token in a specified context window.

Why do we need it?

Context window determines how the previous information in the modal can reconsider for current tokens.
Like it helps to modal to remember the previous data so to generate a meaningful context.


## 2. Self-Attention
It helps us to determine how the previous token is helpful for the next token in the sequence.

It is a architucture where the terms like querry , key, value comes in the transformer.

Q stands for querry = what we want?
K stands for key    = what we can give?
V stands for value  = Final value


They are representation of vectors that are used to find the weighted sum by the formula of softmax and attention

softmax=converts the logits from the transformer into probabilities and it does not have any idea about the meaning of the token it just provide the probability of different inputs .

softmax = exp(xi)/Sum(exp(xi))  from 0 to i

softmax give the percentage of the value that are more closer to the input


xi is the element of the dot product between Q and K 

suppose Q=[1,0] ---1
suppose K=[1,0] ---2
suppose K=[0,1] ---3


than clearly dot product Q.K of 1 and 2 will give 1 and 1 and 3 give 0 and since the resemblance of 1 and 2 are smae than it will be used in the softmax.


softmax for 1 = exp(1)/(exp(0)+exp(1))  which give a value = 0.71

softmax for 0 = exp(0)/(exp(0)+exp(1)) which give a value =0.29

so the final weighed matrix = [0.71,0.29]

0.71 is higher value so the prediction will be aligned towards the 1 not towards 0

it is a basic example but if the value of the matrix increase like Q=[10,20] than it will give the vary large output and the exponential increase will be vary large for value 10 and 20 so to scale it we divide this result with the scaling factor which is denoted by dk which is defined as the standard deveation when the standard mean of Q.K is 0 and variace is 1.



so the final formula of Attention comes to Attention(Q,K,V)=Softmax((QK(tranpose)/square root dk)) V



and this gives the weighed sum .



## 3. Multi-Head Attention

Since we will not only look and wait for self attention to process for each token instead we follow a method of multi head attention in which we divide the task in different heads(h) to distribute the different works . Like head 1 looks and process syntatic things , Head 2 process semantic , Head 3 process the grammer, Head 4 process the positional tokens to preserve the order of token for next predication.  

Each of head perform there own predication for the token and give the ans for each and combine the result.


## 4. Feed-Forward Network(FNN)

In this the output produced by the attention is now being processed to give some meaningful result .
FFN transforms each token's representation independently using the same learned weights.

In this we expand the matrix for example if we got 128 * 256 as a result from the attention than it will convert it into 128 * 1024 make the space for complex calculation that need to happen for each output and converts the result back to 128 * 256 and than other FFN comes and make the result again by expanding and contracting.

Why it is getting lower to 256 instead of remaining to 1024?

Because the embedding vector we have choosen is of 256 length not 1024 and we want to make a structured collection of result to make the transformer easier to implement rather than unstructured size.





## 5. Residual Connections


FFN also need when the processing from multi head attention gets increase because than the modal forgot the initial input and generate random tokens as the gradient decrease so we add the input to each process.

This is called Residual Connection or skip connection


example--

let x=10
f(X)=2

so instead of continuing with the f(x)=2 we do f(x1)=x+FNN(x) and f(x1)=12

and so on .


## 6. Layer Normalization


It is the step in the transformer that rescales the number inside each token's vector so they stay in neat and study way during the training and processiong.


The normalization formula is 

LN(x) = ((x - μ) / √(σ² + ε)) × γ + β


where 
x = individual feature value
μ = mean of token's feature
σ²  = variance of token's feature 
ε  = small constant (prevent zerodivision error)
γ  = Learnable scaling parameter
β = Learnable shifting parameter 



# Date=18/12/2026


# Target Shifting

It is the concept in the context window where the target token is predicted from the input token and than from the target token we predict the other target token and so on.
 
here is a example-
let a=[10,20,30]
target =[20,30,40] 

here for token 10 target is 20 and for 20 it is 30 and it eventually predict the target for 30 which is 40


# Sliding Windows

It is a concept in context window where a token window is generated with overlapping tokens by a fixed sized window length

here is example-

let a=[10,20,30,40]
and let the context window fixed size is 3 

than ans is [10,20,30] and than it generates for next 3 but the last token is now predicted and result will be = [20,30,40]


here two different ids are generated and this will now generate next token id like -[30,40,50], [40,50,60],[50,60,70] and so on..

# Autogressive generation

It uses the predicted token as a subsequent inputs 


# Batch size

It is the number  of the sequence  processed at a give point of time

# Block size

It is the number of tokens in the the particular sequence

# Random Sampling 

It is the method of selecting the varied contexts for training

# Intro to Pytorch and integration in google collab

Used pytorch and connected the github's files with the google collab 

Investigate the tokens and resultent vocabalary variation in the files which uses normal data and cleaned data 

# Tensor

They are multidimensional data that is used to solve complex problem in a short time and efficiently.

# tokenizer to tensor

converted the ids to tensor in google notebook and round trip verification done



#  Date- 19/12/2026

# get_batch function implementation

-difference between batch size and block size was polished
-In this function i implemented following things-
 * made two seperate vectors x and y where x was for input tokens and y was for output tokens
 * used randint function of tensor to predict the random position from the input tensor and use it to create block_size number of tokens to be use later
 * iterate over using for loop upto the randomly generated numbers
 * added the token using the sequence slicing (sliding context method) to x and y
 * made the tensor of x and y lists
 * return the x and y 

 important -
 the tensor uses the cpu by default so i used the to(device) method of tensor to convert  the device to cuda before further calculation and from now i will be using gpu of notebook to efficiently use the complex task and execute them .

# Training Vs Inferance
 Training uses the input sequence for corresponding target sequence
 Inference uses the input sequence without using the target sequence

# Logits
Attention procudes context aware representation. The final linear output layer (lm_head) converts the Transformer's final representation into logits.

# Linear Layers
Intro to linear layers
 # torch.nn.Embedding(vocab_size,embedding_dim)-- #
we do this to convert the input sequence into the embedding vector of size vocab_size
embedding_dim determines the number of values representing each token
embedding matrix shape=[vocab_size,embedding_dim]
(B,T)-->(B,T,C)

here B = Batch_size
T = Sequence length
C= Embedding dimension


---->the main purpose of embedding is to generate a dimension where each token has idea of every token in the learned vocab_size   
     when the particular token is encountered it returns the vocab corresponding to it for further calculation




# Date-20/12/2026

Today following topics are covered
--> Undestanding of Logits
--> Softmax using numpy
--> Calculation of entropy loss using softmax and numpy
--> calculation of entropy loss using PyTorch 
--> used the torch.nn.CrossEntropyLoss() to find the loss


 # softmax calculation
 It is the way of calculating the probability of each input and prediction of the correct token by calculating the loss factor
 Formula===> 
 softmax=expo(each_logit)/(sum of expo(each_logits)) from 0 to n
 

 Important-
 since e raise to power 10 and higher are very large so we normalize the logits by subtraction the maximum logit in the sequence from each so we got the small value for calulation of logits and its value lies between 0 and 1 .

  Once we caluclate the softmax for each logit we calculate the loss factor  by given formula - P(loss)=-log(target_probability)

  target_probability is the probability of the target index int the softmax .
  once it is calculated the magnitude decides what to do next , if the value is large than loss is large and we do not want it so we need small value of loss . If we check the corresponding loss for each target index than we get the tensor of each loss and we calculate the mean  of loss and it is our average loss.

  # Loss by Torch calculation

  PyTorch provides the direct method to calculate loss by formula torch.nn.CrossEntropyLoss()

 criteria=nn.CrossEntropyLoss()

 loss=criteria(logits_t,target_t)


 here 
      logits_t= tensor of logit in datatype=float32 # because logit is decimal number
      target_t= tensor of target in datatype=long  

      logits_t=torch.tensor(logits,dtype=torch.float32)
      target_t=torch.tensor(target_ids,dtype=torch.long)


# Date-21/12/2026

# Calculation of logits from the get_batch function of real data

 Got to know about how we get the logits from the data
 1--> Created the model class that inherits the nn.Module class from the tensor.nn .
 2--> initialised the embidding and positional tensors 


      token_emb=nn.Embedding(num_embeddings=500,embedding_dim=256)
      pos_embeding=nn.Embedding(num_embeddings=128,embedding_dim=256)


 wherr 500 was the vocabolary size of my tokenizer and  embiding size i used 256 

 num_embidding used here was 128 and dim  same as that of embid dim to faciitate the matrix multiplication

3--> initialize the linear layer by using nn.Linear and passed the infeature =256 and out_feature =500 

4--> the final output is calculated by adding the emnidding and positional and than passing it to the linear layer.

4--> the logits are generated in the shape of (4,8,500)

  where 4--> 4 batches
        8--> 8 sequece in one batch
        500--> 500 vocab in each sequence

        the result that is logits is a tensor of dimension (4,8,500)


 # Calculation of losss

  To calculate the loss we have to covert the shape of logits to (32,500)    and the target y which was calculated alongside the x in the get_batch() is in dimension (32).
  
  crossEntropy was calculate using the nn.CrossEntropy() method and than loss is caluclated

  cross=nn.crossEntropy() 
  
  loss=cross(logits,target)

  initially the loss was very random and large it was 6.285892486572266 which need to further backpropogation


# Backpropogation
 

 It is a algrothim  to calculate the gradient of the loss and pass them to the optimizer

 It is done to caluclate the variation of the loss and which input value contribute maximum in the loss

   syntax is loss.backward()

 It does not change anything in the weight and only calculates the gradient   

# Optimizer

 After we got the gradient of each weight we use it against the learning value (lr) and calculate the change in weight and updates the weight after removing the learning value multiply by its gradient


      Wnew= Wold - (grad)(lr)


      lr = 0.01 

  here lr can neither be large or nor be too small so to claculte the exact value of lr we can't do it directly as the weight varies in the iput and one  large value in one weight and one small value in other weight can ruin the result 


  so to overcome it we use the Adam optimizer which check the previous weight and caluculte the next weight keep in the mind the result of previous


  but again when some weight is large we can't ignore them so we use adamW which give the weight decay and  and we subtract it from the weight to optimize and normalize the weight

      

# Date-22/12/2026

 # What is role of optimizer? and how to implement it in a number of batches
 It takes the gradient and calculate the the weight after subtracting weight from the learned value times gradient

 # Training Vs Validation

  Training data was stored in the tens1 and validation data is on tens2

  when we implemented the optimizer we calculated the logits for training and validation data

  then calculated the loss for both the training and validation data.

  this was done to check whether our modal is learning the pattern and reducing the loss or not

  when we found the loss was 6.58 something in validation and traiing data without optimizer we got to know that modal is not learning meaningfull pattern and the loss is very high

  After that i caluclate the loss for both data using the estimate_loss for number of iteration initially 100 iteration and used the optimizer update 

  The loss reduced drastically from 6.58 to 3.22 nearly half in both training and validation data which is a very good demonstration of usefullness of backpropogation algorithm in machine learning.

  # Iteration vs epoch

  Iteration-- It means that the optimizer step will be used once per complete dataset
  Epoch   ---  It means that looking into the complete dataset at once and optimizing each batch 

  # Underfitting & Overfitting

  Underfitting---> It means that when the modal has not learned the patterns in the data

  due to which the training loss and validation loss in very high.


  Overfitting ---> It means that when the modal has learned the patterns in the training data and reduces the loss in the training data but has not yet implemented the pattern in the unknown validation data which cause the loss to increase in the validation data .

  This happen when it has not learned the meaningfull pattern from training.

  That's the practice of more training is done


  # Technique to reduce overfitting 

  * Dropout
  * Weight Decay
  * More training date



  # Implementation of early stopping

  To prevent the modal to iterate continiously even if the loss in the validation data in increasing we use the checkpoints and stop the iteration over a particular value of predifined patience like after 5 continious iteration if loss is still increasing we stop the iteration 

  


# 23/12/2026

 ***Modal.eval()**
 It helps to switch model to the evaluation mode .
 Why ?
 because we don't want to generate next token by providing the model resources each time so it is like exam of our model and we turn off the training model mode to know how much it has learned yet and also we use torch.no_grad() to prevent the model to calculate the gradient each time to save memory and execute fasterr


 That' s reason we use the checkpoint method like when it not give a good result we stop it 


 # Why last logits extraction

 When we generate the next token we use the last logit becaue it helps the autogressive generation the help to move in a prescribed direction as per the last token


 Ex- When we type something in google it autocomplete the word withe the last word not the first although the first word play role but the deciding factor for next outcome is last


 # Temperature

 **Temperature**-- It's value is greater than 0 . It is the parameter that influence the final next token 

  If its value is large the answer will be more wide and creative as it has freedom to choose the token that has less probobility 
  If its value is small the anwer will be defined and concentrated , used when the answer need more correction


  why ?


  It is applied on logits , like normalize the probability by dividing the logits with temperature reduces the difference between the logits  and probobality will be similar and closer after softmax .



  # torch.multinomial()

  It is a function in PyTorch which choose the random logits from a sequence despite any probobality

  It is opposite to greedy selection which only select the high probability token


  # Autogressive Generation

  It generate the next token based on previous tokens and append the tokens into the previous token until the end reached .

  I tested this by making the function name generate()  which implement all the feature i have learned today 

  and inside it i generated the tokens based of temperature and logits produced by the real data and looped through it for 5 times 


  final output [10,20,23,42,32,260,32,73,32]


  the input ids are randomly choosen here 



  # Self Attention implementation


  Generated the querry , key, value and for a input x find the shape of Q , V, K which was [2,8,64]  because the model dimension was 2 head dim was 8 .


  