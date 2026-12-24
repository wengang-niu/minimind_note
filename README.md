# minimind学习笔记

## 预训练

+ 预训练数据
```
cd dataset
wget -O pretrain_t2t_mini.jsonl 'https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/pretrain_t2t_mini.jsonl'
```
+ 预训练
```
cd trainer
python train_pretrain.py
```
RTX3090 24GB 训练约30min


+ 推理

```
python eval_llm.py --weight pretrain
```
![alt text](docs/image.png)
