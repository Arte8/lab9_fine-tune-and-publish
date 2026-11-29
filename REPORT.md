# Lakeshore Ticket Sorter — Experimental Report

**Humber College — AI511**  
**AIGC 5005 — Lab 09: Fine-Tune and Publish**

## Results

At 300 training examples, TF-IDF achieved a mean validation accuracy of 86.53%, while full DistilBERT fine-tuning achieved 90.14%; their final held-out test accuracies were 83.75% and 87.50%, respectively.

The selected DistilBERT model achieved a test macro F1 score of 87.76%, compared with 83.70% for TF-IDF.

## Analysis

The learning curve demonstrates that fine-tuning does not consistently outperform traditional machine learning methods when training data is limited. At 50 examples, TF-IDF achieved 67.92% mean validation accuracy, compared with 50.83% for full fine-tuning. At 100 examples, the difference narrowed considerably.

With 300 examples, full fine-tuning surpassed both TF-IDF and head-only fine-tuning. Its validation accuracy ranged from 88.33% to 91.67% across three seeds, indicating improved stability relative to its smaller training samples.

One possible explanation is that TF-IDF efficiently captures distinctive keywords associated with the four service queues. Another is that full fine-tuning requires sufficient labelled examples to adapt pretrained contextual representations without becoming overly sensitive to individual training samples.

The second explanation was investigated by comparing performance and variability across three training sample sizes and three random seeds. The keyword explanation remains a hypothesis because no feature attribution analysis was performed.

## Supplementary evaluation

On the supplementary 40-message dataset, full DistilBERT achieved 95% accuracy and macro F1, compared with 92.50% accuracy for TF-IDF.

These results should be interpreted cautiously because the supplementary messages may contain clearer category indicators than the generated test dataset. The synthetic training and evaluation environments may also overestimate performance compared with authentic customer support requests.

## Recommendation and limitations

Full DistilBERT fine-tuning is recommended when sufficient labelled training data and computational resources are available. TF-IDF remains a practical alternative for smaller datasets or environments with limited computing resources.

This recommendation would change if evaluation on authentic customer support messages showed that the transformer's additional computational cost did not produce meaningful improvements.

The primary limitation is the use of invented customer support data. Future work should incorporate authentic, anonymized messages, additional random seeds and more detailed error analysis before considering production deployment.