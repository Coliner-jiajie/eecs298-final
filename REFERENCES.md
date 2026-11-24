# 参考文献（11/24 核对；核对方式：网页检索确认作者、标题、会议/期刊与年份）

## A. 课程指定（Canvas 第 8 节原文格式）
1. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-Based Learning Applied to Document Recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
2. Yang, J., et al. (2023). MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification. *Scientific Data*, 10, Article 41. https://doi.org/10.1038/s41597-022-01721-8
3. Adebayo, J., et al. (2018). Sanity Checks for Saliency Maps. *Advances in Neural Information Processing Systems*, 31.
4. Kendall, A., & Gal, Y. (2017). What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision? *Advances in Neural Information Processing Systems*, 30.
5. Goodfellow, I., et al. (2014). Generative Adversarial Nets. *Advances in Neural Information Processing Systems*, 27.

## B. 补充文献（已核对）
**生成模型**
6. Kingma, D. P., & Welling, M. (2014). Auto-Encoding Variational Bayes. arXiv:1312.6114（ICLR 2014；检索结果确认 arXiv 记录与作者，未直接确认会议名，会议信息为通行引用）。
7. Sohn, K., Lee, H., & Yan, X. (2015). Learning Structured Output Representation using Deep Conditional Generative Models. *Advances in Neural Information Processing Systems*, 28.（已确认）
**显著性方法**
8. Simonyan, K., Vedaldi, A., & Zisserman, A. (2014). Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps. arXiv:1312.6034（2014 年 4 月修订版；梯度显著图）。
9. Springenberg, J. T., Dosovitskiy, A., Brox, T., & Riedmiller, M. (2015). Striving for Simplicity: The All Convolutional Net. ICLR 2015 workshop track, arXiv:1412.6806（Guided Backprop 的出处；检索结果确认标题、作者、会议，"引导反向传播出自该文"依据通行引用，未在检索摘要中直接确认）。
10. Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. *Proceedings of the 34th International Conference on Machine Learning (PMLR 70)*, 3319–3328.（已确认；Integrated Gradients）
11. Smilkov, D., Thorat, N., Kim, B., Viégas, F., & Wattenberg, M. (2017). SmoothGrad: removing noise by adding noise. arXiv:1706.03825.（已确认）
12. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV 2017*（扩展版见 IJCV 2019；arXiv:1610.02391）。（已确认；含 Guided Grad-CAM）
**忠实度 / 扰动检验**
13. Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized Input Sampling for Explanation of Black-box Models. *British Machine Vision Conference (BMVC) 2018*, arXiv:1806.07421.（已确认；deletion / insertion 指标）
14. Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the Visualization of What a Deep Neural Network Has Learned. *IEEE Transactions on Neural Networks and Learning Systems*, 28(11), 2660–2673. https://doi.org/10.1109/TNNLS.2016.2599820（已确认；区域扰动评估热图）
15. Hooker, S., Erhan, D., Kindermans, P.-J., & Kim, B. (2019). A Benchmark for Interpretability Methods in Deep Neural Networks. *Advances in Neural Information Processing Systems*, 32, 9737–9748.（已确认；ROAR）
**标签随机化、不确定性、增强**
16. Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2017). Understanding Deep Learning Requires Rethinking Generalization. *ICLR 2017*, arXiv:1611.03530.（已确认；网络可拟合随机标签）
17. Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. *Proceedings of the 33rd International Conference on Machine Learning (PMLR 48)*, 1050–1059.（已确认；MC Dropout）
18. Simard, P. Y., Steinkraus, D., & Platt, J. C. (2003). Best Practices for Convolutional Neural Networks Applied to Visual Document Analysis. *Proceedings of the Seventh International Conference on Document Analysis and Recognition (ICDAR)*, Edinburgh.（已确认；MNIST 上弹性形变增强）
19. Antoniou, A., Storkey, A., & Edwards, H. (2017). Data Augmentation Generative Adversarial Networks. arXiv:1711.04340（后以 "Augmenting Image Classifiers Using Data Augmentation Generative Adversarial Networks" 发表于 ICANN 2018）。（已确认）
20. Frid-Adar, M., Diamant, I., Klang, E., Amitai, M., Goldberger, J., & Greenspan, H. (2018). GAN-based synthetic medical image augmentation for increased CNN performance in liver lesion classification. *Neurocomputing*, 321.（已确认卷号与年份；页码未核对，不写）
**小组展示相关**
21. Ghosal, S., & Shah, P. (2021). A deep-learning toolkit for visualization and interpretation of segmented medical images. *Cell Reports Methods*, 1(7), 100107. https://doi.org/10.1016/j.crmeth.2021.100107（已确认标题与卷期；arXiv 预印本标题为 "Interpretable and synergistic deep learning for visual explanation and statistical estimations of segmentation of disease features from medical images"，arXiv:2011.05791）。
**未在本次会话中逐条检索（通行引用，写入前再核一次）**
22. Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*, arXiv:1412.6980.

## C. 各文献在项目中的用途
| 编号 | 用途 |
|---|---|
| 1 | MNIST 数据集 |
| 2 | MedMNIST/PathMNIST 背景与未来迁移 |
| 3 | 参数/标签随机化检验、输入主导、指标（Spearman、SSIM、HOG） |
| 4 | 预测不确定性的概念（我们用 MC Dropout [17] 与 softmax 熵） |
| 5, 6, 7 | 生成模型：GAN 背景，VAE 与条件 VAE（本项目所用） |
| 8–12 | 七种显著性方法（Gradient, Gradient-SG, Grad⊙Input[3], IG, Guided BP, GradCAM, Guided GradCAM） |
| 13–15 | deletion/insertion 与区域扰动忠实度评估的出处与局限 |
| 16 | 随机标签可被记住，是标签随机化检验的前提 |
| 17 | MC Dropout |
| 18 | MNIST 上的弹性形变增强 |
| 19, 20 | 生成式数据增强的相关工作（通用与医学） |
| 21 | 小组展示的医学分割应用与提出的三层验证 |
| 22 | 优化器 |

## D. 3 页报告与 12 页展示的建议引用子集
报告（空间紧）：[1][2][3][4][5][6][7][10][12][13][16]；展示：以 [1][3][6][7][10][13][16] 为主，其余放备份页或 Q&A。

## E. 用于对照学界共识的文献（11/24 补充核对：作者、标题、会议与年份已检索确认）
23. Azizi, S., Kornblith, S., Saharia, C., Norouzi, M., & Fleet, D. J. (2023). Synthetic Data from Diffusion Models Improves ImageNet Classification. *Transactions on Machine Learning Research (TMLR)*, arXiv:2304.08466.（带外部预训练知识的生成器可使合成数据有益）
24. Nie, W., Zhang, Y., & Patel, A. (2018). A Theoretical Explanation for Perplexing Behaviors of Backpropagation-based Visualizations. *Proceedings of the 35th International Conference on Machine Learning (PMLR 80)*, 3809–3818.（Guided Backprop 主要做部分输入恢复）
25. Hendrycks, D., & Gimpel, K. (2017). A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. *ICLR 2017*, arXiv:1610.02136.（最大 softmax 概率可检测错误分类）
26. He, R., Sun, S., Yu, X., Xue, C., Zhang, W., Torr, P., Bai, S., & Qi, X. (2023). Is synthetic data from generative models ready for image recognition? *ICLR 2023*, arXiv:2210.07574.（合成与真实数据的域差距；用 CLIP 过滤不可靠图像）
27. Ancona, M., Ceolini, E., Öztireli, C., & Gross, M. (2018). Towards better understanding of gradient-based attribution methods for deep neural networks. *ICLR 2018*, arXiv:1711.06104.（Gradient⊙Input 与 ε-LRP、DeepLIFT 等方法的关系）
28. Tsipras, D., Santurkar, S., Engstrom, L., Turner, A., & Mądry, A. (2019). Robustness May Be at Odds with Accuracy. *ICLR 2019*, arXiv:1805.12152.（鲁棒训练改变梯度的感知对齐）
29. Adebayo, J., Muelly, M., Liccardi, I., & Kim, B. (2020). Debugging Tests for Model Explanations. *Advances in Neural Information Processing Systems*, 33, arXiv:2011.05429.（解释对模型/数据缺陷的检测效果有限）
**未检索核实、仅凭记忆的说法，引用前先核对**：Yin et al. 2019（频域视角的稳健性）、Hendrycks & Dietterich 2019（ImageNet-C）、Rudin 2019、Kindermans et al. 2019。
