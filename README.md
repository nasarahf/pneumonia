#Pneumonia Detection from Chest X-Rays

Classifies pediatric chest X-rays as normal or pneumonia, comparing a small CNN trained from scratch with a fine-tuned ResNet-50. Built in TensorFlow/Keras.

Data

PneumoniaMNIST (CC BY 4.0): 5,856 images split into 4,708 train, 524 validation, and 624 test. About 74% of the training images are pneumonia.

Results

Test set, 624 images:

                                   threshold	accuracy	 auc	    sensitivity	specificity
CNN (28px)	                        0.500	    85.6%	     95.6%	   97.7%	     65.4%
ResNet-50 baseline (28px)	          0.500    	84.0%	     92.1%	   97.4%	     61.5%
ResNet-50 (128px)	                  0.500	    91.8%	     98.6%	   99.2%	     79.5%
ResNet-50 (128px), tuned threshold	0.442	    91.3%	     98.6%	   99.2%	     78.2%

The final ResNet-50 missed 4 of 390 pneumonia cases. Most of its errors were false positives (43 of 234 normal images).
A first ResNet-50 on the 28×28 images reached 84.8% accuracy, no better than the 93,000-parameter CNN. The later version added higher resolution, augmentation, class weights, and checkpointing.
The threshold was chosen on the validation set, not the test set.

Limitations

The images are small, pediatric, and from a single source, and the model has not been tested on outside data. 

Run it

Open pneumonia_xray_classification.ipynb in Google Colab, select a GPU runtime, and run all cells. The data downloads automatically. Results vary slightly between runs.
