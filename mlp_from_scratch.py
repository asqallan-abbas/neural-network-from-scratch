import numpy as np
rng=np.random.default_rng(7)
def data(n=900):
    centers=np.array([[0,0],[3,3],[-3,3]]); X=[];y=[]
    for i,c in enumerate(centers):
        X.append(rng.normal(c,0.8,(n//3,2))); y += [i]*(n//3)
    X=np.vstack(X); y=np.array(y); idx=rng.permutation(len(y)); return X[idx],y[idx]
X,y=data(); X=(X-X.mean(0))/X.std(0); split=700
Xtr,ytr,Xte,yte=X[:split],y[:split],X[split:],y[split:]
Y=np.eye(3)[ytr]
W1=rng.normal(0,0.5,(2,16)); b1=np.zeros(16); W2=rng.normal(0,0.5,(16,3)); b2=np.zeros(3)
for epoch in range(300):
    h=np.tanh(Xtr@W1+b1); logits=h@W2+b2; e=np.exp(logits-logits.max(1,keepdims=True)); p=e/e.sum(1,keepdims=True)
    dlogits=(p-Y)/len(Xtr); dW2=h.T@dlogits; db2=dlogits.sum(0)
    dh=(dlogits@W2.T)*(1-h*h); dW1=Xtr.T@dh; db1=dh.sum(0)
    for W,d in [(W1,dW1),(b1,db1),(W2,dW2),(b2,db2)]: W-=0.1*d
    if epoch%100==0: print(epoch,"loss",round(float(-np.log(p[np.arange(len(ytr)),ytr]+1e-9).mean()),4))
pred=np.argmax(np.tanh(Xte@W1+b1)@W2+b2,axis=1)
print("test_accuracy",round(float((pred==yte).mean()),4))
print("confusion_matrix"); print(np.array([[int(((yte==i)&(pred==j)).sum()) for j in range(3)] for i in range(3)]))
