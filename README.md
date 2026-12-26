# loopkv-lab

Mô hình hữu hạn **chính xác** (số hữu tỉ `Fraction`, thư viện chuẩn thuần)
của việc tái dùng KV cache trong Transformer vòng lặp (looped LM), tự hình
thức hoá từ abstract của bài
[Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models](https://arxiv.org/abs/2612.41143)
(Mengqi Li, Xiao Li, arXiv:2612.41143, nộp 24/12/2026).

> Chỉ đọc abstract. Model Ouro/ARLoop đóng băng, chính sách half-KV
> 1133/1222, $2R-3$ lớp prefix và số liệu vLLM của bài báo **không** được
> tái lập ở đây. Mọi con số dưới đây là của mô hình nhỏ tự định nghĩa
> trong repo này.

## Mô hình

- $R$ lượt (pass) cho mỗi token. Chính sách là mặt nạ $m \in \{0,1\}^R$:
  KV của lượt $r$ được giữ lại (và được đọc sau) iff $m_r = 1$.
- Token $t$ có embedding vô hướng $x_t$; hidden state cập nhật mỗi lượt
  $h \leftarrow \alpha h + \beta \cdot \text{read} + x_t/R$, trong đó
  `read` là trung bình các KV đã giữ nhìn thấy được ở lượt đó (KV cùng
  lượt của token trước + các lượt trước đã giữ của chính token).
  KV ghi ở lượt $r$ là hidden state sau lượt $r$, **kể cả khi bị bỏ** —
  lượt bị bỏ vẫn định hình lần ghi sau qua hidden state. Đó là ghép nối
  đọc/ghi mà bài báo mô tả.
- Tách vai ghi/đọc: cache dựng (prefill) theo mặt nạ ghi $w$, token truy
  vấn decode đọc theo mặt nạ đọc $r$.
  $\text{score}(w,r) = -|\text{decode}(w,r) - \text{decode}(\text{full},\text{full})|$
  exact. Đường chéo $w=r$ là "mỗi chính sách tự xây cache"; cột
  $w=\text{full}$ là "đọc cache tham chiếu"; ngoài đường chéo là cấy cache.
- Instance cơ sở: 6 token $x=(1,-1/2,3/4,1/4,-1/4,5/8)$, truy vấn
  $q=1/2$, $\alpha=\beta=1/2$; census toàn bộ mặt nạ $R=2..6$.

Chạy: `python3 -m unittest discover -s tests` (15 test) và
`python3 -m benchmarks.bench` (10 bảng, ~3 giây).

## Phát hiện chính

1. **Đảo hạng đọc/ghi là hệ quả của ghép nối, tăng theo $R$ và $\beta$**:
   tỉ lệ cặp chính sách đảo thứ tự giữa "đọc cache đầy đủ" và "tự xây"
   là 0/6 ($R=2$), 2/28, 10/120, 47/496, 198/2016 ($R=6$) — tiến về
   ~10%. $\beta=0$ (không đọc cache) mọi điểm bằng nhau exact; tăng
   $\beta$ từ 1/4 lên 3/2 đảo hạng 5→13/120 tại $R=4$. Khớp dạng khẳng
   định 1133 hơn 1222 khi đọc cache Ouro nhưng thua khi tự xây.
2. **Ở cùng ngân sách giữ, chính sách tốt nhất lật hẳn**: census
   $R=4,5,6$, giữ $k\ge2$ lượt — người đọc cache đầy đủ tốt nhất giữ
   $k$ lượt **cuối**; người tự xây tốt nhất giữ lượt **đầu + $k-1$ lượt
   cuối**. Chỉ $k=1$ hai vai trùng nhau (lượt cuối). Đánh giá chính sách
   trên cache tham chiếu vì thế chọn sai cấu trúc, không chỉ sai thứ hạng.
3. **Cấy cache thắng cả hai đường chéo ở 15–18% cặp**: 36/240 ($R=4$),
   728/4032 ($R=6$). Cặp cấy tốt nhất luôn là ghi đầy đủ, đọc bỏ lượt
   đầu — người ghi tốt nhất không phải người đọc tốt nhất.
4. **Lượt không ai đọc vẫn lan truyền**: lật một bit ghi ở lượt mà
   người đọc không đọc vẫn đổi output decode ở 272/512 ca ($R=4$),
   8256/12288 ($R=6$, 67%) — qua hidden state vào các lần ghi sau.
5. **Không chia sẻ prefix được giữa các chính sách hai-khe**: $2^R-R-1$
   chính sách giữ $\ge2$ lượt cho đúng $2^R-R-1$ nội dung cache giữ lại
   **khác nhau** ($R=2..7$ census) — không hai chính sách nào dùng chung
   một prefix nguyên vẹn trong mô hình này.
6. **Lớp prefix hiệu dụng do lượt đọc cao nhất quyết định**: người đọc
   có lượt đọc cao nhất $s$ phân biệt đúng $2^{s+1}$ lớp người ghi
   (giá trị cache ở lượt $r$ chỉ phụ thuộc mặt nạ ghi ở các lượt
   $\le r$ — kiểm chứng exact từng phần tử). Đọc đầy đủ phân biệt mọi
   người ghi; không đọc gì thì mọi cache như nhau. Đây là dạng rút gọn
   của khẳng định lớp prefix trong abstract: khoá lớp phải chứa ít
   nhất tiền tố mặt nạ tới lượt đọc cao nhất.
7. **Critical path prefill là $n+R-1$ hoặc $R$, không có ở giữa**: bất
   kỳ mặt nạ giữ không rỗng nào cũng cho đường tới hạn $n+R-1$ (tuyến
   tính theo độ dài prompt, hệ số góc 1 bất kể giữ lượt nào); chỉ mặt
   nạ rỗng mới song song hoá token hoàn toàn (đường tới hạn $R$).
   Giữ ít lượt hơn không rút ngắn critical path — chỉ bỏ hẳn mới được.
8. **Tái dùng sai khoá lớp hỏng lặng lẽ 100% nhưng không luôn hại**:
   đọc cache cùng ngân sách theo thứ tự khe thay vì danh tính lượt đổi
   output ở 54/54 cặp ($R=4$), mất điểm trung bình chỉ 0,0030 và đúng
   một nửa số cặp *được* điểm — hỏng không có tín hiệu, và kiểm tra
   "điểm có giảm không" không phát hiện được.
9. **RTR-RO (tái dùng lượt cuối chỉ-đọc qua độ sâu) luôn thắng cắt
   ngắn**: dựng ở $R_0=4$, decode ở $R_1=12$ bằng 4 khe/token thay vì
   12, điểm $-0{,}220$ so $-0{,}289$ của dừng ở 4 lượt (native $=0$);
   khoảng cách tăng theo $R_1$. Lượt thêm vẫn đáng chạy trên cache cũ,
   nhưng không thay được cache native cùng độ sâu.

## English summary

Exact finite model (rational arithmetic, stdlib only) of KV-cache reuse
in looped Transformers, self-formalised from the abstract of
arXiv:2612.41143. A policy is a retain-mask over R passes; discarded
passes still reshape later writes through the hidden state. Census over
all writer×reader mask pairs (R=2..6) shows: reader-vs-self-built rank
reversals grow to ~10% of pairs; at equal retain budget the best reader
keeps the last k passes while the best self-builder keeps first+last,
so reference-cache evaluation picks the wrong structure; transplants
beat both diagonals in 15–18% of pairs; flipping an unread writer pass
changes decode output in up to 67% of cases; two-slot policies share no
identical prefix; a reader distinguishes exactly 2^(s+1) writer classes
where s is its highest read pass; prefill critical path is n+R−1 for
any nonempty mask and R only for the empty mask; wrong-class-key slot
reuse silently changes 100% of outputs yet helps half the pairs;
read-only terminal reuse across depths always beats truncation.
