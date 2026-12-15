> **Prototype results, kept for the record.** Made in a separate prototype repository (Colab and Modal GPUs) before the
> re-ranking code was ported here. Its candidates are not the same as `hybrid-qonly` in this repository: the prototype's
> hybrid picks one fusion weight per domain and gets dev 0.3678, against 0.3525 here. Compare rows inside this file, not
> with results/metrics/. The systems that were rerun here on our own candidates (`rerank-m3ft-qonly` and the ReasonRank rows)
> are in the main tables. Query names: cur = the current question, q2 = + the last 2 earlier questions, qo = + all earlier
> questions (= q-all), rw = rewritten by Qwen2.5-7B-Instruct; gold-* use the gold answers.
> "Weight of first stage" is 1 − `--fuse-weight`.

# Stage 3: re-ranking

Macro nDCG@10 over the 11 domains. The weight of the first stage in '+first' rows is chosen on train (for the fine-tuned base-ft-qo and m3-ft-qo: on the 20% of train conversations they were not trained on, so its train column is not comparable with the others). Hybrid train lists use leave-one-conversation-out weights. 95% CI: paired bootstrap over conversations against the first stage of the same candidates, no correction for multiple comparisons.

reasonrank-qo re-orders the top 20 of m3-qo [hybrid]; 1 of 858 answers had no readable ranking and keep the m3-qo order.

reasonrank-ft-qo re-orders the top 20 of m3-ft-qo [hybrid]; 0 of 858 answers had no readable ranking and keep the m3-ft-qo order.

## Earlier questions only (realistic)

| candidates | system | weight of first stage | train | dev | Δ dev vs first stage | 95% CI | verdict |
|---|---|---|---|---|---|---|---|
| BM25 | first stage | - | 0.2992 | 0.2922 | - | - | - |
| bge-base | first stage | - | 0.3639 | 0.3214 | - | - | - |
| hybrid | first stage | - | 0.4024 | 0.3678 | - | - | - |
| BM25 | base-cur | 0.0 | 0.2556 | 0.2429 | -0.0493 | [-0.0815, -0.0175] | CI excludes 0: first stage better |
| BM25 | base-cur+first | 0.7 | 0.3168 | 0.3018 | +0.0096 | [-0.0024, +0.0219] | CI includes 0 |
| bge-base | base-cur | 0.0 | 0.2392 | 0.2378 | -0.0836 | [-0.1121, -0.0553] | CI excludes 0: first stage better |
| bge-base | base-cur+first | 0.9 | 0.3716 | 0.3271 | +0.0057 | [+0.0002, +0.0115] | CI excludes 0: re-ranked better |
| hybrid | base-cur | 0.0 | 0.2565 | 0.2478 | -0.1200 | [-0.1494, -0.0908] | CI excludes 0: first stage better |
| hybrid | base-cur+first | 0.8 | 0.4073 | 0.3744 | +0.0066 | [-0.0028, +0.0158] | CI includes 0 |
| BM25 | base-q2 | 0.0 | 0.3044 | 0.2881 | -0.0041 | [-0.0355, +0.0264] | CI includes 0 |
| BM25 | base-q2+first | 0.4 | 0.3404 | 0.3176 | +0.0254 | [+0.0061, +0.0449] | CI excludes 0: re-ranked better |
| bge-base | base-q2 | 0.0 | 0.2864 | 0.2767 | -0.0447 | [-0.0704, -0.0181] | CI excludes 0: first stage better |
| bge-base | base-q2+first | 0.7 | 0.3726 | 0.3313 | +0.0099 | [-0.0012, +0.0209] | CI includes 0 |
| hybrid | base-q2 | 0.0 | 0.2989 | 0.2874 | -0.0804 | [-0.1079, -0.0529] | CI excludes 0: first stage better |
| hybrid | base-q2+first | 0.8 | 0.4067 | 0.3734 | +0.0056 | [-0.0020, +0.0132] | CI includes 0 |
| BM25 | base-qo | 0.0 | 0.3082 | 0.2883 | -0.0039 | [-0.0354, +0.0266] | CI includes 0 |
| BM25 | base-qo+first | 0.3 | 0.3431 | 0.3139 | +0.0217 | [-0.0010, +0.0443] | CI includes 0 |
| bge-base | base-qo | 0.0 | 0.2930 | 0.2725 | -0.0489 | [-0.0739, -0.0229] | CI excludes 0: first stage better |
| bge-base | base-qo+first | 0.7 | 0.3739 | 0.3331 | +0.0117 | [+0.0006, +0.0228] | CI excludes 0: re-ranked better |
| hybrid | base-qo | 0.0 | 0.3044 | 0.2839 | -0.0839 | [-0.1109, -0.0570] | CI excludes 0: first stage better |
| hybrid | base-qo+first | 0.8 | 0.4090 | 0.3739 | +0.0061 | [-0.0017, +0.0139] | CI includes 0 |
| BM25 | base-rw | 0.0 | 0.2878 | 0.2730 | -0.0193 | [-0.0513, +0.0127] | CI includes 0 |
| BM25 | base-rw+first | 0.4 | 0.3327 | 0.3111 | +0.0189 | [-0.0013, +0.0390] | CI includes 0 |
| bge-base | base-rw | 0.0 | 0.2632 | 0.2548 | -0.0666 | [-0.0938, -0.0390] | CI excludes 0: first stage better |
| bge-base | base-rw+first | 0.8 | 0.3783 | 0.3321 | +0.0108 | [+0.0030, +0.0188] | CI excludes 0: re-ranked better |
| hybrid | base-rw | 0.0 | 0.2843 | 0.2707 | -0.0971 | [-0.1263, -0.0684] | CI excludes 0: first stage better |
| hybrid | base-rw+first | 0.8 | 0.4124 | 0.3763 | +0.0085 | [+0.0002, +0.0170] | CI excludes 0: re-ranked better |
| BM25 | m3-cur | 0.0 | 0.3538 | 0.3481 | +0.0559 | [+0.0284, +0.0846] | CI excludes 0: re-ranked better |
| BM25 | m3-cur+first | 0.3 | 0.3678 | 0.3651 | +0.0729 | [+0.0523, +0.0939] | CI excludes 0: re-ranked better |
| bge-base | m3-cur | 0.0 | 0.3609 | 0.3473 | +0.0259 | [-0.0017, +0.0550] | CI includes 0 |
| bge-base | m3-cur+first | 0.5 | 0.3985 | 0.3803 | +0.0589 | [+0.0419, +0.0763] | CI excludes 0: re-ranked better |
| hybrid | m3-cur | 0.0 | 0.3690 | 0.3565 | -0.0113 | [-0.0401, +0.0180] | CI includes 0 |
| hybrid | m3-cur+first | 0.7 | 0.4271 | 0.4041 | +0.0364 | [+0.0235, +0.0491] | CI excludes 0: re-ranked better |
| BM25 | m3-q2 | 0.0 | 0.3981 | 0.4052 | +0.1130 | [+0.0863, +0.1407] | CI excludes 0: re-ranked better |
| BM25 | m3-q2+first | 0.1 | 0.4015 | 0.4086 | +0.1164 | [+0.0922, +0.1419] | CI excludes 0: re-ranked better |
| bge-base | m3-q2 | 0.0 | 0.4024 | 0.4043 | +0.0830 | [+0.0541, +0.1131] | CI excludes 0: re-ranked better |
| bge-base | m3-q2+first | 0.4 | 0.4224 | 0.3977 | +0.0763 | [+0.0569, +0.0965] | CI excludes 0: re-ranked better |
| hybrid | m3-q2 | 0.0 | 0.4129 | 0.4144 | +0.0466 | [+0.0178, +0.0768] | CI excludes 0: re-ranked better |
| hybrid | m3-q2+first | 0.4 | 0.4461 | 0.4222 | +0.0544 | [+0.0347, +0.0751] | CI excludes 0: re-ranked better |
| BM25 | m3-qo | 0.0 | 0.4047 | 0.4063 | +0.1141 | [+0.0874, +0.1418] | CI excludes 0: re-ranked better |
| BM25 | m3-qo+first | 0.1 | 0.4076 | 0.4106 | +0.1184 | [+0.0943, +0.1437] | CI excludes 0: re-ranked better |
| bge-base | m3-qo | 0.0 | 0.4055 | 0.4042 | +0.0828 | [+0.0535, +0.1136] | CI excludes 0: re-ranked better |
| bge-base | m3-qo+first | 0.3 | 0.4236 | 0.4104 | +0.0890 | [+0.0680, +0.1112] | CI excludes 0: re-ranked better |
| hybrid | m3-qo | 0.0 | 0.4185 | 0.4140 | +0.0462 | [+0.0177, +0.0773] | CI excludes 0: re-ranked better |
| hybrid | m3-qo+first | 0.3 | 0.4472 | 0.4263 | +0.0585 | [+0.0370, +0.0816] | CI excludes 0: re-ranked better |
| BM25 | m3-rw | 0.0 | 0.3853 | 0.3880 | +0.0958 | [+0.0670, +0.1254] | CI excludes 0: re-ranked better |
| BM25 | m3-rw+first | 0.1 | 0.3911 | 0.3988 | +0.1066 | [+0.0805, +0.1338] | CI excludes 0: re-ranked better |
| bge-base | m3-rw | 0.0 | 0.3894 | 0.3829 | +0.0615 | [+0.0338, +0.0907] | CI excludes 0: re-ranked better |
| bge-base | m3-rw+first | 0.3 | 0.4095 | 0.4037 | +0.0823 | [+0.0626, +0.1033] | CI excludes 0: re-ranked better |
| hybrid | m3-rw | 0.0 | 0.4016 | 0.3953 | +0.0275 | [-0.0011, +0.0578] | CI includes 0 |
| hybrid | m3-rw+first | 0.5 | 0.4376 | 0.4204 | +0.0526 | [+0.0351, +0.0699] | CI excludes 0: re-ranked better |
| BM25 | base-ft-qo | 0.0 | 0.3836 | 0.4163 | +0.1241 | [+0.0914, +0.1565] | CI excludes 0: re-ranked better |
| BM25 | base-ft-qo+first | 0.2 | 0.4113 | 0.4361 | +0.1439 | [+0.1171, +0.1704] | CI excludes 0: re-ranked better |
| bge-base | base-ft-qo | 0.0 | 0.3979 | 0.4115 | +0.0901 | [+0.0605, +0.1205] | CI excludes 0: re-ranked better |
| bge-base | base-ft-qo+first | 0.4 | 0.4556 | 0.4382 | +0.1168 | [+0.0951, +0.1387] | CI excludes 0: re-ranked better |
| hybrid | base-ft-qo | 0.0 | 0.4107 | 0.4234 | +0.0556 | [+0.0222, +0.0891] | CI excludes 0: re-ranked better |
| hybrid | base-ft-qo+first | 0.4 | 0.4709 | 0.4656 | +0.0978 | [+0.0755, +0.1200] | CI excludes 0: re-ranked better |
| BM25 | m3-ft-qo | 0.0 | 0.4485 | 0.4826 | +0.1904 | [+0.1562, +0.2258] | CI excludes 0: re-ranked better |
| BM25 | m3-ft-qo+first | 0.2 | 0.4676 | 0.4825 | +0.1903 | [+0.1627, +0.2185] | CI excludes 0: re-ranked better |
| bge-base | m3-ft-qo | 0.0 | 0.4598 | 0.4927 | +0.1713 | [+0.1351, +0.2080] | CI excludes 0: re-ranked better |
| bge-base | m3-ft-qo+first | 0.3 | 0.5022 | 0.4907 | +0.1693 | [+0.1420, +0.1972] | CI excludes 0: re-ranked better |
| hybrid | m3-ft-qo | 0.0 | 0.4792 | 0.5021 | +0.1343 | [+0.0965, +0.1728] | CI excludes 0: re-ranked better |
| hybrid | m3-ft-qo+first | 0.4 | 0.5242 | 0.5010 | +0.1332 | [+0.1089, +0.1580] | CI excludes 0: re-ranked better |
| hybrid | qwen4b-qo | 0.0 | 0.4566 | 0.4140 | +0.0462 | [+0.0145, +0.0764] | CI excludes 0: re-ranked better |
| hybrid | qwen4b-qo+first | 0.3 | 0.4779 | 0.4290 | +0.0612 | [+0.0382, +0.0839] | CI excludes 0: re-ranked better |
| hybrid | qwen8b-qo | 0.0 | 0.4681 | 0.4326 | +0.0648 | [+0.0338, +0.0953] | CI excludes 0: re-ranked better |
| hybrid | qwen8b-qo+first | 0.3 | 0.4873 | 0.4447 | +0.0769 | [+0.0532, +0.1004] | CI excludes 0: re-ranked better |
| hybrid | reasonrank-qo | 0.0 | - | 0.4701 | +0.1023 | [+0.0733, +0.1322] | CI excludes 0: re-ranked better |
| hybrid | reasonrank-qo+m3-qo | 0.5 | - | 0.4648 | +0.0970 | [+0.0702, +0.1253] | CI excludes 0: re-ranked better |
| hybrid | reasonrank-ft-qo | 0.0 | - | 0.5205 | +0.1527 | [+0.1209, +0.1845] | CI excludes 0: re-ranked better |
| hybrid | reasonrank-ft-qo+m3-ft-qo | 0.5 | - | 0.5410 | +0.1732 | [+0.1399, +0.2066] | CI excludes 0: re-ranked better |

Dev nDCG@10 by turn depth, hybrid candidates (mean over turns):

| system | T1 (n=211) | T2 (n=211) | T3 (n=211) | T4 (n=121) | T5+ (n=104) |
|---|---|---|---|---|---|
| first-stage [hybrid] | 0.3231 | 0.3590 | 0.4115 | 0.4135 | 0.4589 |
| base-cur [hybrid] | 0.2858 | 0.2599 | 0.2056 | 0.2331 | 0.2677 |
| base-cur+first [hybrid] | 0.3364 | 0.3700 | 0.4094 | 0.4085 | 0.4611 |
| base-q2 [hybrid] | 0.2858 | 0.3014 | 0.2921 | 0.2798 | 0.3012 |
| base-q2+first [hybrid] | 0.3364 | 0.3661 | 0.4114 | 0.4103 | 0.4529 |
| base-qo [hybrid] | 0.2858 | 0.3014 | 0.2921 | 0.2640 | 0.2719 |
| base-qo+first [hybrid] | 0.3364 | 0.3661 | 0.4114 | 0.4121 | 0.4550 |
| base-rw [hybrid] | 0.2858 | 0.2927 | 0.2512 | 0.2667 | 0.2861 |
| base-rw+first [hybrid] | 0.3364 | 0.3731 | 0.4196 | 0.4138 | 0.4533 |
| m3-cur [hybrid] | 0.4229 | 0.3653 | 0.3633 | 0.3690 | 0.3997 |
| m3-cur+first [hybrid] | 0.3636 | 0.4075 | 0.4474 | 0.4530 | 0.4982 |
| m3-q2 [hybrid] | 0.4229 | 0.4301 | 0.4511 | 0.4260 | 0.4826 |
| m3-q2+first [hybrid] | 0.4006 | 0.4219 | 0.4683 | 0.4752 | 0.4905 |
| m3-qo [hybrid] | 0.4229 | 0.4301 | 0.4511 | 0.4333 | 0.4641 |
| m3-qo+first [hybrid] | 0.4129 | 0.4285 | 0.4651 | 0.4749 | 0.4880 |
| m3-rw [hybrid] | 0.4229 | 0.4239 | 0.4365 | 0.4045 | 0.4323 |
| m3-rw+first [hybrid] | 0.3801 | 0.4368 | 0.4788 | 0.4494 | 0.4863 |
| base-ft-qo [hybrid] | 0.3938 | 0.4277 | 0.4576 | 0.4730 | 0.4696 |
| base-ft-qo+first [hybrid] | 0.4292 | 0.4668 | 0.5019 | 0.5199 | 0.5177 |
| m3-ft-qo [hybrid] | 0.4821 | 0.4928 | 0.5222 | 0.5339 | 0.5869 |
| m3-ft-qo+first [hybrid] | 0.4571 | 0.4931 | 0.5253 | 0.5457 | 0.5830 |
| qwen4b-qo [hybrid] | 0.4033 | 0.4052 | 0.4304 | 0.4517 | 0.5706 |
| qwen4b-qo+first [hybrid] | 0.4019 | 0.4201 | 0.4608 | 0.4877 | 0.5562 |
| qwen8b-qo [hybrid] | 0.3970 | 0.4283 | 0.4588 | 0.4816 | 0.5889 |
| qwen8b-qo+first [hybrid] | 0.3938 | 0.4413 | 0.4857 | 0.5045 | 0.5778 |
| reasonrank-qo [hybrid] | 0.4576 | 0.4787 | 0.4857 | 0.5118 | 0.5465 |
| reasonrank-qo+m3-qo [hybrid] | 0.4573 | 0.4766 | 0.4906 | 0.5023 | 0.5250 |
| reasonrank-ft-qo [hybrid] | 0.4938 | 0.4846 | 0.5523 | 0.5405 | 0.5891 |
| reasonrank-ft-qo+m3-ft-qo [hybrid] | 0.5171 | 0.5091 | 0.5698 | 0.5786 | 0.5980 |

Dev nDCG@10 by domain, hybrid candidates (mean over turns):

| system | biology (n=115) | drones (n=38) | earth_science (n=133) | economics (n=92) | hardware (n=58) | law (n=66) | medicalsciences (n=44) | politics (n=54) | psychology (n=99) | robotics (n=75) | sustainable_living (n=84) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first-stage [hybrid] | 0.4015 | 0.2822 | 0.4640 | 0.3531 | 0.3098 | 0.2904 | 0.3558 | 0.4133 | 0.4296 | 0.3199 | 0.4262 |
| base-cur [hybrid] | 0.3198 | 0.2779 | 0.1988 | 0.2209 | 0.2193 | 0.2428 | 0.1824 | 0.2503 | 0.2714 | 0.2456 | 0.2962 |
| base-cur+first [hybrid] | 0.4051 | 0.3197 | 0.4460 | 0.3501 | 0.3058 | 0.3185 | 0.3231 | 0.4151 | 0.4386 | 0.3526 | 0.4439 |
| base-q2 [hybrid] | 0.3659 | 0.2766 | 0.2732 | 0.2716 | 0.2653 | 0.2883 | 0.2346 | 0.3065 | 0.2925 | 0.3035 | 0.2833 |
| base-q2+first [hybrid] | 0.3951 | 0.3118 | 0.4546 | 0.3452 | 0.3150 | 0.3036 | 0.3384 | 0.4204 | 0.4478 | 0.3451 | 0.4306 |
| base-qo [hybrid] | 0.3688 | 0.2745 | 0.2553 | 0.2527 | 0.2655 | 0.2687 | 0.2506 | 0.3211 | 0.2793 | 0.2951 | 0.2908 |
| base-qo+first [hybrid] | 0.3971 | 0.3134 | 0.4604 | 0.3425 | 0.3112 | 0.3049 | 0.3414 | 0.4236 | 0.4404 | 0.3432 | 0.4343 |
| base-rw [hybrid] | 0.3545 | 0.2792 | 0.2396 | 0.2437 | 0.2330 | 0.2640 | 0.2010 | 0.2676 | 0.3050 | 0.2816 | 0.3080 |
| base-rw+first [hybrid] | 0.4073 | 0.3294 | 0.4589 | 0.3537 | 0.3028 | 0.3023 | 0.3287 | 0.4040 | 0.4509 | 0.3555 | 0.4454 |
| m3-cur [hybrid] | 0.5226 | 0.3051 | 0.4791 | 0.3423 | 0.2528 | 0.2776 | 0.2279 | 0.3642 | 0.3848 | 0.3088 | 0.4565 |
| m3-cur+first [hybrid] | 0.4593 | 0.3424 | 0.5242 | 0.3939 | 0.3113 | 0.3291 | 0.3002 | 0.4764 | 0.4432 | 0.3734 | 0.4921 |
| m3-q2 [hybrid] | 0.5315 | 0.3671 | 0.5157 | 0.4654 | 0.3046 | 0.3710 | 0.2575 | 0.4232 | 0.4429 | 0.3996 | 0.4794 |
| m3-q2+first [hybrid] | 0.4938 | 0.3673 | 0.5258 | 0.4342 | 0.3016 | 0.3862 | 0.2853 | 0.4546 | 0.4577 | 0.4346 | 0.5034 |
| m3-qo [hybrid] | 0.5370 | 0.3768 | 0.5068 | 0.4592 | 0.2985 | 0.3606 | 0.2601 | 0.4356 | 0.4464 | 0.3870 | 0.4861 |
| m3-qo+first [hybrid] | 0.4983 | 0.3807 | 0.5312 | 0.4458 | 0.3020 | 0.3964 | 0.3021 | 0.4564 | 0.4608 | 0.4054 | 0.5096 |
| m3-rw [hybrid] | 0.5349 | 0.3319 | 0.5321 | 0.3993 | 0.2738 | 0.3198 | 0.2700 | 0.3752 | 0.4695 | 0.3608 | 0.4807 |
| m3-rw+first [hybrid] | 0.4948 | 0.3460 | 0.5292 | 0.4122 | 0.3087 | 0.3441 | 0.3328 | 0.4807 | 0.4508 | 0.3941 | 0.5306 |
| base-ft-qo [hybrid] | 0.5961 | 0.4068 | 0.4771 | 0.3255 | 0.3339 | 0.4156 | 0.3840 | 0.4423 | 0.4563 | 0.3437 | 0.4763 |
| base-ft-qo+first [hybrid] | 0.5452 | 0.4029 | 0.5474 | 0.4218 | 0.3714 | 0.4459 | 0.4379 | 0.5186 | 0.4840 | 0.4009 | 0.5458 |
| m3-ft-qo [hybrid] | 0.6579 | 0.4895 | 0.5855 | 0.4347 | 0.4714 | 0.5203 | 0.4235 | 0.5797 | 0.4564 | 0.3691 | 0.5350 |
| m3-ft-qo+first [hybrid] | 0.5584 | 0.4679 | 0.5943 | 0.4545 | 0.4631 | 0.5094 | 0.4371 | 0.5926 | 0.4582 | 0.4282 | 0.5468 |
| qwen4b-qo [hybrid] | 0.5338 | 0.2801 | 0.5098 | 0.4374 | 0.2728 | 0.3273 | 0.3953 | 0.4535 | 0.4605 | 0.4224 | 0.4613 |
| qwen4b-qo+first [hybrid] | 0.5083 | 0.2793 | 0.5270 | 0.4503 | 0.2991 | 0.3528 | 0.3991 | 0.4764 | 0.4762 | 0.4389 | 0.5116 |
| qwen8b-qo [hybrid] | 0.5516 | 0.2956 | 0.5222 | 0.4794 | 0.3131 | 0.3936 | 0.3983 | 0.4464 | 0.4287 | 0.4570 | 0.4730 |
| qwen8b-qo+first [hybrid] | 0.5238 | 0.2944 | 0.5392 | 0.4673 | 0.3515 | 0.4165 | 0.4013 | 0.4657 | 0.4555 | 0.4519 | 0.5241 |
| reasonrank-qo [hybrid] | 0.5718 | 0.4236 | 0.5439 | 0.5004 | 0.3591 | 0.4245 | 0.3618 | 0.5229 | 0.4574 | 0.4631 | 0.5424 |
| reasonrank-qo+m3-qo [hybrid] | 0.5668 | 0.4219 | 0.5403 | 0.5108 | 0.3420 | 0.4035 | 0.3396 | 0.5137 | 0.4681 | 0.4577 | 0.5483 |
| reasonrank-ft-qo [hybrid] | 0.5902 | 0.5247 | 0.5677 | 0.4909 | 0.4025 | 0.5269 | 0.5652 | 0.5778 | 0.4485 | 0.4470 | 0.5839 |
| reasonrank-ft-qo+m3-ft-qo [hybrid] | 0.6444 | 0.5426 | 0.6011 | 0.4863 | 0.4497 | 0.5551 | 0.5494 | 0.6089 | 0.4526 | 0.4645 | 0.5968 |

## Gold-answer history

| candidates | system | weight of first stage | train | dev | Δ dev vs first stage | 95% CI | verdict |
|---|---|---|---|---|---|---|---|
| BM25 | first stage | - | 0.4539 | 0.4382 | - | - | - |
| bge-base | first stage | - | 0.4410 | 0.3853 | - | - | - |
| hybrid | first stage | - | 0.5166 | 0.4602 | - | - | - |
| BM25 | gold-base-cur | 0.0 | 0.2669 | 0.2601 | -0.1781 | [-0.2109, -0.1456] | CI excludes 0: first stage better |
| BM25 | gold-base-cur+first | 0.9 | 0.4537 | 0.4366 | -0.0016 | [-0.0088, +0.0057] | CI includes 0 |
| bge-base | gold-base-cur | 0.0 | 0.2488 | 0.2443 | -0.1410 | [-0.1715, -0.1108] | CI excludes 0: first stage better |
| bge-base | gold-base-cur+first | 0.9 | 0.4438 | 0.3896 | +0.0043 | [-0.0017, +0.0108] | CI includes 0 |
| hybrid | gold-base-cur | 0.0 | 0.2726 | 0.2663 | -0.1939 | [-0.2245, -0.1638] | CI excludes 0: first stage better |
| hybrid | gold-base-cur+first | 0.9 | 0.5107 | 0.4577 | -0.0025 | [-0.0100, +0.0049] | CI includes 0 |
| BM25 | gold-base-last2 | 0.0 | 0.2260 | 0.2106 | -0.2276 | [-0.2617, -0.1937] | CI excludes 0: first stage better |
| BM25 | gold-base-last2+first | 0.9 | 0.4486 | 0.4380 | -0.0002 | [-0.0084, +0.0078] | CI includes 0 |
| bge-base | gold-base-last2 | 0.0 | 0.2101 | 0.1963 | -0.1890 | [-0.2217, -0.1573] | CI excludes 0: first stage better |
| bge-base | gold-base-last2+first | 0.9 | 0.4404 | 0.3880 | +0.0027 | [-0.0048, +0.0103] | CI includes 0 |
| hybrid | gold-base-last2 | 0.0 | 0.2241 | 0.2074 | -0.2528 | [-0.2855, -0.2207] | CI excludes 0: first stage better |
| hybrid | gold-base-last2+first | 0.9 | 0.5074 | 0.4566 | -0.0036 | [-0.0119, +0.0046] | CI includes 0 |
| BM25 | gold-base-full | 0.0 | 0.2221 | 0.1986 | -0.2396 | [-0.2758, -0.2047] | CI excludes 0: first stage better |
| BM25 | gold-base-full+first | 0.9 | 0.4455 | 0.4338 | -0.0045 | [-0.0127, +0.0037] | CI includes 0 |
| bge-base | gold-base-full | 0.0 | 0.1965 | 0.1783 | -0.2071 | [-0.2415, -0.1733] | CI excludes 0: first stage better |
| bge-base | gold-base-full+first | 0.9 | 0.4328 | 0.3824 | -0.0029 | [-0.0099, +0.0040] | CI includes 0 |
| hybrid | gold-base-full | 0.0 | 0.2110 | 0.1903 | -0.2699 | [-0.3045, -0.2369] | CI excludes 0: first stage better |
| hybrid | gold-base-full+first | 0.9 | 0.5011 | 0.4527 | -0.0075 | [-0.0158, +0.0003] | CI includes 0 |

Dev nDCG@10 by turn depth, hybrid candidates (mean over turns):

| system | T1 (n=211) | T2 (n=211) | T3 (n=211) | T4 (n=121) | T5+ (n=104) |
|---|---|---|---|---|---|
| gold-first-stage [hybrid] | 0.3210 | 0.5336 | 0.5539 | 0.5740 | 0.5541 |
| gold-base-cur [hybrid] | 0.2911 | 0.2874 | 0.2277 | 0.2577 | 0.3008 |
| gold-base-cur+first [hybrid] | 0.3256 | 0.5265 | 0.5509 | 0.5585 | 0.5481 |
| gold-base-last2 [hybrid] | 0.2911 | 0.2016 | 0.1567 | 0.2041 | 0.1921 |
| gold-base-last2+first [hybrid] | 0.3256 | 0.5197 | 0.5384 | 0.5755 | 0.5565 |
| gold-base-full [hybrid] | 0.2911 | 0.2016 | 0.1567 | 0.1097 | 0.0995 |
| gold-base-full+first [hybrid] | 0.3256 | 0.5197 | 0.5384 | 0.5547 | 0.5184 |

Dev nDCG@10 by domain, hybrid candidates (mean over turns):

| system | biology (n=115) | drones (n=38) | earth_science (n=133) | economics (n=92) | hardware (n=58) | law (n=66) | medicalsciences (n=44) | politics (n=54) | psychology (n=99) | robotics (n=75) | sustainable_living (n=84) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gold-first-stage [hybrid] | 0.6121 | 0.3773 | 0.6128 | 0.4768 | 0.3802 | 0.3255 | 0.3017 | 0.4083 | 0.5489 | 0.5049 | 0.5135 |
| gold-base-cur [hybrid] | 0.3312 | 0.2742 | 0.2015 | 0.2336 | 0.2160 | 0.2473 | 0.1895 | 0.2494 | 0.3296 | 0.2940 | 0.3624 |
| gold-base-cur+first [hybrid] | 0.5999 | 0.3860 | 0.6027 | 0.4571 | 0.3606 | 0.3237 | 0.3139 | 0.4108 | 0.5557 | 0.5060 | 0.5180 |
| gold-base-last2 [hybrid] | 0.2870 | 0.1635 | 0.1695 | 0.1514 | 0.2043 | 0.1613 | 0.1854 | 0.2231 | 0.2274 | 0.2120 | 0.2963 |
| gold-base-last2+first [hybrid] | 0.6000 | 0.3797 | 0.5979 | 0.4554 | 0.3835 | 0.3240 | 0.3125 | 0.3985 | 0.5572 | 0.5067 | 0.5066 |
| gold-base-full [hybrid] | 0.2311 | 0.1672 | 0.1273 | 0.1263 | 0.1621 | 0.1809 | 0.1802 | 0.2868 | 0.2026 | 0.1842 | 0.2444 |
| gold-base-full+first [hybrid] | 0.5795 | 0.3825 | 0.5651 | 0.4618 | 0.3788 | 0.3306 | 0.3219 | 0.4095 | 0.5549 | 0.4902 | 0.5046 |

