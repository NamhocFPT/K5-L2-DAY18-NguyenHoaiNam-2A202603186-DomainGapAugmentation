# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603186
Link fork GitHub: https://github.com/NamhocFPT/K5-L2-DAY18-NguyenHoaiNam-2A202603186-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà nhãn, tập test_real có 97 car và 27 person: giữ nguyên 111 box, chỉnh 9, thêm 4 và xóa 23. Tập real_train có 132 car và 14 person: giữ nguyên 137, chỉnh 5, thêm 4 và xóa 35. Nhãn gán sẵn từ YOLO26x mắc ba kiểu lỗi chính. Kiểu thứ nhất là box thừa trên nắp capo của xe gắn camera: nhiều ảnh như r047, r058 và r066–r069 có box car rộng ở đáy ảnh. Kiểu thứ hai là gán sai theo quy tắc: ở r029, người đang đạp xe đạp bên phải bị gán person nên mình xóa. Kiểu thứ ba là bỏ sót và box trùng: ở r058 model chỉ gán 1 trong 4 người đi bộ trên vỉa hè, còn ở r028 có hai box (0,142)–(27,173) và (15,143)–(27,173) chồng lên cùng một xe nên mình gộp lại.

Bản thân mình cũng mắc lỗi ở lần rà đầu: chưa xóa hết box nắp capo ở r066–r069, gán 3 người đi bộ ở r058 thành car, gán một ô tô ở xa trong r029 thành person, và thêm vài box xe chỉ khoảng 6×5 px ở r047, r055. Sau khi soát lại, mình đã sửa hết các lỗi này. Trường hợp khó nhất là r067: một chiếc xe chỉ lộ phần đuôi ở mép trái, vùng (0,164)–(18,187). Lúc đầu mình xóa rồi gán nhầm thành person, phóng to mới thấy biển số nên sửa lại thành car. Với box sát ngưỡng, mình bỏ phần lớn box có cả hai cạnh dưới khoảng 12 px vì ở cỡ đó gần như không nhìn ra hình dạng vật, giữ lại dễ thành nhãn nhiễu. Mình vẫn giữ vài box sát ngưỡng còn nhận ra hình xe, như r046 (10×9 px) và r073 (12×12 px), nên ranh giới này vẫn mang tính chủ quan.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 54.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 55.8 | 65.8 | 45.9 | 93.8 |
| synth_only | 45.4 | 56.4 | 34.4 | 100.0 |

Trên ảnh thật, real_only đạt 55.8 AP50, còn synth_only chỉ đạt 45.4. Synth_only đạt 100.0 trên ảnh synth, nên domain gap là 54.6 điểm. Lỗi chủ yếu của model là bỏ sót chứ ít khi đoán sai: recall chỉ 38.7 trong khi precision là 87.3. Model sót 79 trên 124 vật, trong đó 52 vật cao dưới 25 px. Lớp person yếu nhất, chỉ đạt 34.4.

Một ví dụ rõ là r028 (góc trên trái của synth_only_misses.jpg). Người đứng ở vùng (230,134)–(249,180), cỡ 19×46 px, không hề nhỏ nhưng vẫn bị sót. Ảnh này sót tổng cộng 11 vật, trong đó có 4 người. Cảnh ngược sáng, khá tối, và người đứng sát hàng xe đỗ. Trong khi đó, người trong ảnh synth thường đứng một mình, to, giữa đường, phía sau là xe buýt (xem synth_only_batch.jpg). Vì vậy model chưa quen với người nhỏ, bị che hoặc lẫn vào nền xe.

Một khác biệt thật/synth thấy rất rõ ở r011 (giữa phải): có một khung vàng rộng ở đáy ảnh, tức là model đoán nắp capo xe camera là car. Ảnh CARLA không có nắp capo nên model chưa từng thấy vùng này. Ngoài ra, ảnh synth có nhiều cảnh đêm, mưa và sương, còn ảnh thật là ban ngày với nhiều xe nhỏ ở xa.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Thu1: Mình đoán rằng thêm ảnh synth sẽ bổ sung hình ảnh người và xe mà 30 ảnh thật còn thiếu. Mình thêm 200 ảnh synth lấy ngẫu nhiên, không lọc (100 đêm, 95 mưa, 49 sương). AP50 lên 58.7 (+2.9), nhưng person gần như không đổi (45.7), nên lượt sau mình thử giảm số lượng synth.

Thu2: Giả thuyết là 100 ảnh synth là đủ và ít bị lấn át bởi miền mô phỏng hơn. Mình vẫn lấy ngẫu nhiên, không lọc (54 đêm, 46 mưa, 29 sương). Kết quả 58.5, ngang thu1, nên số lượng synth không phải yếu tố quyết định. Mình giữ 100 ảnh cho train nhanh và chuyển sang thử augmentation.

Thu3: Lật ngang là cách đơn giản để có thêm góc nhìn mà không làm sai nhãn. Thêm fliplr 0.5 đưa AP50 lên 62.4 (+3.9), person tăng mạnh lên 52.8 (+7.4), nên mình giữ. Trong thu3_batch.jpg, chữ "CARLA" bị lật ngược nhưng box vẫn khớp vật.

Thu4: Vì model sót nhiều người và vật nhỏ, mình dán thêm người và xe nhỏ vào ảnh thật (thêm 30 ảnh). AP50 lên 65.0 (+2.6), person 57.2, recall 66.9, số vật sót giảm từ 53 xuống 43. Đổi lại precision giảm 4.9, còn 72.2. Mình vẫn giữ vì có ích cho person. Trong thu4_augmented.jpg, vật dán có màu đậm kiểu CARLA, không có bóng, có chỗ xe dán đè lên xe thật. Trong thu4_batch.jpg, ở r058_c1 có một người dán nằm lọt trong box ô tô, nên đây là kiểu nhãn dễ gây nhiễu.

Thu5: Mình kỳ vọng mosaic thu nhỏ vật và đa dạng bối cảnh, từ đó tăng recall vật nhỏ. AP50 chỉ tăng 0.7 lên 65.7, nằm trong mức dao động, còn recall lại giảm 2.4. Giả thuyết không được xác nhận. Trong thu5_batch.jpg, mỗi ô ghép 3–4 ảnh, vật bị cắt ở đường ghép, r058 lặp lại nhiều lần và có vùng xám lớn.

Thu6: Lúc này ảnh thật chỉ chiếm 30 trên 160 ảnh, nên mình lặp ảnh thật 3 lần để cân lại tỉ lệ thật/synth. AP50 đạt 65.8 (+0.1), recall lên 68.5 nhưng person giảm còn 56.0, cho thấy kết quả đã chững. Trong thu6_batch.jpg vẫn có nhiều ô lặp cùng một cảnh xe buýt CARLA với một người.

Thu7: Ảnh thật trong test đều là cảnh ban ngày, trong khi khoảng một nửa ảnh synth là cảnh đêm. Mình giữ nguyên cấu hình thu6 và chỉ đổi cách chọn synth: lọc `night: 0` để lấy 100 ảnh synth ban ngày. AP50 lên 67.2 (+1.4 so với thu6), car 76.1, person 58.2 (+2.2). Precision tăng rõ từ 74.6 lên 79.6, recall giảm nhẹ từ 68.5 xuống 66.1. Như vậy bỏ cảnh đêm giúp model ít đoán sai hơn, vì nó không còn phải học kiểu ánh sáng không có trong ảnh thật. Đây là lượt tốt nhất nên mình chọn làm cấu hình cuối.

Nhìn chung, số vật bị sót giảm dần: real_only 53, thu4 43, thu5 45, thu6 41. Số vật nhỏ dưới 25 px bị sót đi từ 34 xuống 28, 29 rồi 25.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 55.8 | 65.8 | 45.9 | 58.9 | 81.1 | 93.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 45.4 | 56.4 | 34.4 | 38.7 | 87.3 | 100.0 |
| thu7 | 90+100+30 | 400 | 480 | 10 | 67.2 | 76.1 | 58.2 | 66.1 | 79.6 | 100.0 |
| thu6 | 90+100+30 | 400 | 480 | 10 | 65.8 | 75.6 | 56.0 | 68.5 | 74.6 | 100.0 |
| thu5 | 30+100+30 | 400 | 480 | 10 | 65.7 | 73.8 | 57.5 | 64.5 | 72.7 | 99.8 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 65.0 | 72.7 | 57.2 | 66.9 | 72.2 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 62.4 | 72.0 | 52.8 | 65.3 | 77.1 | 99.7 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 58.7 | 71.7 | 45.7 | 62.9 | 77.2 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.5 | 71.7 | 45.4 | 59.7 | 74.7 | 99.7 |

Cấu hình được chọn là thu7 với AP50 thật 67.2, hơn real_only 11.4 điểm. Trong đó car tăng 10.3, person tăng 12.3 và recall tăng 7.2. Ba yếu tố giúp nhiều nhất là lật ngang (+3.9), thêm synth (+2.7) và dán vật thể (+2.6), tiếp theo là lọc bỏ synth ban đêm (+1.4). Số lượng synth gần như không ảnh hưởng: 100 và 200 ảnh chỉ chênh 0.2 điểm. Mosaic (+0.7) và lặp ảnh thật (+0.1) đều nằm trong mức dao động nên chưa thể coi là có ích. Các lượt thu4–thu6 làm precision giảm từ 81.1 xuống còn khoảng 72–75. Lọc synth ban đêm ở thu7 kéo precision lên lại 79.6, gần bằng real_only, trong khi recall vẫn cao hơn 7.2 điểm.

Giới hạn lớn nhất là chỉ có 24 ảnh (124 vật, 27 người) vừa dùng để chọn cấu hình vừa dùng để đo. Vì vậy rất dễ chọn trúng một cấu hình "may mắn". Thu4 đến thu7 chỉ nằm trong khoảng 65.0–67.2, chênh nhau 2.2 điểm, và mỗi cấu hình mới chạy với một seed, nên thứ hạng giữa chúng chưa đáng tin. Mức +11.4 hiện tại cũng chưa đạt mục tiêu +15 trên tập chấm riêng.
