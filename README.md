# Public-Domain AI Singing Studio

Phiên bản 0.2 (2026-12-05). Hệ thống **hát đúng từng nốt trên sheet** cho nhạc thiếu nhi Bob & Ana:
đọc sheet (MusicXML/ABC/MXL), hát bằng giọng tổng hợp có giấy phép thương mại, tự tạo nhạc đệm từ
hợp âm trên sheet, **tự đo lại cao độ và nhịp so với sheet trước khi xuất**, rồi xuất WAV, MP3, MIDI,
lời có thời gian và hồ sơ bản quyền.

Không dùng text-to-music để "hát lại" bài có sẵn: mô hình kiểu đó tự sáng tác lại giai điệu.
Ở đây cao độ và trường độ của từng nốt được ép theo sheet, sau đó được đo lại.

## CLEAR LYRICS — chế độ bắt buộc cho Bob & Ana (tiếng Anh)

Khi làm nhạc thiếu nhi, dùng lệnh này thay cho `studio.py render`:

```sh
python -m pdsing.clear_lyrics songs/we-wish-you-a-merry-christmas --out output/christmas-clear-01
python -m unittest discover -s tests -p 'test_clear_lyrics.py' -v
```

- Không thay nốt, tempo, lời, form hoặc sheet gốc. Bản cấu hình dùng để render được sao chép vào thư mục tạm.
- Tăng mức phụ âm 20%, giảm reverb xuống 2%, tắt jitter hợp xướng, giọng cao hơn nhạc nền ít nhất 8 dB theo RMS.
- Whisper medium (hoặc `--model large-v3`) nghe lại từng đoạn trên mỗi vocal khô và trên bản phối WAV.
- WER phải bằng 0 cho từng đoạn: không thiếu, thừa, thay hoặc đảo từ. Các nốt đo được phải đạt QA và MIDI phải trùng score.
- Không có mô hình nhận dạng hoặc có lỗi thì chặn. Không dùng force để vượt cổng này.
- Thư mục đích phải mới. Không đạt: chỉ xuất `clear_lyrics_report.json`; không có bản final. Đạt: audio nằm trong `review_audio/`, trạng thái READY_FOR_HUMAN_REVIEW.
- Người duyệt phải nghe toàn bài, kiểm tra phát âm từng âm tiết, âm cuối, trọng âm, độ tự nhiên, và so với sheet trước khi đăng. ASR đúng toàn bộ chữ không chứng minh phát âm hoàn hảo. Chỉ số 100% là tiêu chuẩn mục tiêu, chưa phải cam kết chất lượng thực tế.
- Phiên bản hiện dùng Piper/WORLD; không tự động thay bằng DiffSinger/OpenUtau. Chưa chạy lại bài mẫu bằng preset này; kết quả cũ ở README không phải kết quả của chế độ mới. Chưa hỗ trợ OMR ảnh/PDF tự động; cần chuyển sheet sang MusicXML đã duyệt.
- Với trẻ em, không dùng giọng bị méo hoặc phụ âm mờ dù ASR nhận dạng đúng. Xem xét voicebank có giấy phép thương mại nếu giọng tổng hợp hiện tại không đạt.

## Chạy nhanh (chế độ cũ, không dùng để duyệt nhạc thiếu nhi)

```sh
pip install -r requirements.txt      # cần ffmpeg có libmp3lame
python -m unittest discover -s tests -v
python studio.py voices
python studio.py render songs/we-wish-you-a-merry-christmas          # -> output/we-wish-you-a-merry-christmas/
```

Lần chạy đầu tự tải mô hình giọng (~63 MB mỗi giọng) từ huggingface.co/rhasspy/piper-voices vào `cache/voices/`.
Không cần GPU: bài We Wish You (1:29, 2 giọng, 252 nốt) mất khoảng 2 phút trên CPU 4 nhân.

## Kết quả đã chạy thật (2026-12-05, CPU 4 nhân, không GPU)

| Bài | Nốt hát | Lệch cao độ (trung vị / lớn nhất) | Vào nốt lệch (trung vị) | MIDI = sheet | Máy nghe rõ lời (Whisper small) | QA |
|---|---|---|---|---|---|---|
| We Wish You a Merry Christmas (bé gái + bé trai, 3 lời + điệp khúc) | 252 | 0 / 10 cent | 12-15 ms | đúng 100 % | 0.59 (gái), 0.75 (trai) | ĐẠT |
| We Wish You v0.2.1: hạ tông Đô → Sol (D4-D5), hát theo cả câu, giọng bé gái ljspeech-high | 252 | 0 cent | trong ±50 ms | đúng 100 % | 0.74 (gái), 0.70 (trai) | ĐẠT |
| Twinkle Twinkle, lời tiếng Anh (bé gái, song ca) | 126 | 0 / 0 cent | 8-9 ms | đúng 100 % | 0.61-0.84 | ĐẠT |
| Twinkle Twinkle, lời tiếng Việt (bé gái) | 42 | 0 / 0 cent | 5 ms | đúng 100 % | ~0.25 (bỏ qua dấu) | **CHẶN** |

Nói thẳng những gì chưa tốt:
- Giọng là giọng nói tổng hợp được kéo dài và ép cao độ (speech-to-singing). Đúng nốt tuyệt đối nhưng
  nghe vẫn "máy" hơn ca sĩ thật hay mô hình hát như ACE-Step; độ rõ lời tiếng Anh 0.6-0.85.
- Tiếng Việt: hệ thống chạy đủ (phiên âm, giọng VAIS-1000, cao độ đúng 100 %), nhưng lời hát còn khó nghe
  (máy nghe được khoảng 25 % chữ). QA tự chặn xuất file; chỉ dùng `--force` để nghe thử.
- v0.2.1 (Duyen: "hát rõ lời hơn, giọng trẻ em bình thường, không lên cao quá"):
  - `phrase_mode` cho giọng tiếng Anh: đọc cả câu một lần rồi cắt từng âm tiết ở chỗ năng lượng thấp nhất
    (nối âm tự nhiên). Thử nghiệm 3 đoạn: Whisper nghe đúng 0.40 → 0.85 (bé gái), 0.60 → 0.80 (bé trai).
  - `transpose` trong song.json: hạ tông có chủ đích, giữ nguyên mọi quãng, trường độ, nhịp; MIDI ghi
    hóa biểu mới, QA kiểm `written_midi + transpose == midi`. Không bao giờ tự hạ tông.
  - Phụ âm hữu thanh kéo dài trong lời nói ("Christ" = k + r dài) được cắt bớt để nguyên âm vào đúng phách;
    âm tiết yếu (mạo từ "a") đọc riêng; độ to các âm tiết trong câu được cân lại.
  - QA vào nốt chỉ tính khung có cao độ đúng và đủ to (không tính nhầm phụ âm "s").
  - VITS có nhiễu ngẫu nhiên nên mỗi lần render hơi khác: nếu QA chặn thì render lại (như thu lại một take).
- Chỉ số Whisper dao động giữa các lần đo vì Whisper không được huấn luyện cho giọng hát; xem nó là chỉ báo.

## Quy trình

```
sheet (MusicXML/ABC) ──> khóa score (SHA-256) ──> trải form (lời 1, điệp khúc, lời 2...) ──> âm tiết + phiên âm
      │                                                                                       │
      └── crosscheck với bản PD/CC0 khác (PDMX)                         giọng Piper (giấy phép thương mại)
                                                                                              │
          nhạc đệm từ hợp âm trên sheet  <──  QA: pYIN từng nốt, vào nốt, Whisper  <──  WORLD: ép cao độ + trường độ
                     │
                     └──> final.wav / final.mp3 (-14 LUFS), vocal.wav, instrumental.wav, song.mid (có lời),
                          lyrics.lrc, lyrics_timing.json, qa_report.json, license.json, locked_score.json
```

1. **Đọc sheet** (`pdsing/score.py`, music21): mọi nốt, dấu nối (gộp thành 1 nốt hát), nhiều lời (verse 1-2-3),
   hợp âm in trên sheet, staccato, nhịp, tempo. Thiếu tempo thì bắt buộc khai báo `--bpm`/`song.json` kèm lý do.
   Từ chối nốt hoa mỹ (grace note) và hợp âm trong bè giai điệu thay vì đoán.
2. **Form** (`song.json`): mỗi đoạn chép nguyên các ô nhịp, chỉ đổi dòng lời. Melisma (một chữ kéo qua 2 nốt) giữ nguyên.
3. **Hát** (`pdsing/singer.py`): mỗi âm tiết được giọng Piper nói tự nhiên, cắt thành phụ âm đầu | nguyên âm | phụ âm cuối;
   phụ âm đầu đặt ngay trước phách, nguyên âm giữ đúng trường độ nốt, phụ âm cuối đóng nốt, staccato nhả ở 60 %.
   WORLD vocoder thay toàn bộ cao độ bằng tần số chuẩn của nốt (A4 = 440 Hz). Không vibrato, không luyến láy;
   chỉ có đoạn nối 20 ms giữa hai nốt liền (QA bỏ qua đoạn này). Tiếng Việt: hát nguyên câu rồi cắt theo từng chữ.
4. **QA** (`pdsing/qa.py`): đo pYIN từng nốt (giới hạn ±35 cent), thời điểm nguyên âm vào so với phách (±50 ms),
   tỉ lệ có tiếng, Whisper đọc lại lời; MIDI xuất ra phải trùng sheet từng nốt. Không đạt thì **không xuất final**.
5. **Nhạc đệm** (`pdsing/accomp.py`): bass, đàn điện, đàn gảy, chuông glockenspiel đánh đúng giai điệu, lục lạc Giáng Sinh,
   trống nhẹ; tất cả tổng hợp bằng code, không dùng sample/SoundFont của bên thứ ba. Không có hợp âm trên sheet thì tự hòa âm
   bằng hợp âm bậc I-ii-IV-V-vi (ghi rõ "auto" trong license.json).
6. **Xuất** (`pdsing/pipeline.py`): -14 LUFS, đỉnh -1 dBTP; giọng to hơn nhạc 4 dB (chỉnh `vocal_over_music_db`).

## Giọng có trong hệ thống (`voices/registry.json`)

| id | Giọng | Mô hình gốc | Giấy phép dữ liệu |
|---|---|---|---|
| child_girl_en | bé gái (tổng hợp) | en_US-ljspeech-medium | Public domain |
| child_boy_en | bé trai (tổng hợp) | en_US-bryce-medium | Public domain |
| female_en / female2_en | nữ | ljspeech / kristin | Public domain |
| male_en / male2_en | nam (hát thấp 1 quãng tám, khai báo rõ) | bryce / john | Public domain |
| child_girl_vi / female_vi | bé gái / nữ tiếng Việt | vi_VN-vais1000-medium | CC BY 4.0 (phải ghi nguồn) |

Song ca: `"voice": "child_girl_en+child_boy_en"`. Hợp xướng: `"voice": "choir"` (4 giọng, lệch thời gian ±8 ms).
Đã loại vì không cho thương mại: hfc_female/hfc_male, ryan, vivos (CC BY-NC-SA), lessac (Blizzard), 25hours_single (không rõ giấy phép).
Giọng trẻ em là giọng **tổng hợp** (dịch formant từ giọng người lớn), không thu hay nhân bản giọng một em bé thật.

## Tìm sheet hợp pháp

- `python studio.py pdmx-fetch` tải bộ **PDMX** (≈250 nghìn sheet MuseScore được người đăng phát hành CC0 hoặc Public Domain Mark,
  1,6 GB, kiểm tra SHA-256) vào `cache/pdmx/`.
- `python studio.py pdmx-search "twinkle twinkle"` chỉ trả về bản CC0/PD, đánh dấu REVIEW_REQUIRED.
- `python studio.py crosscheck <score.musicxml> "<tên bài>"` so giai điệu (không phụ thuộc giọng/tông) với các bản PDMX.
  We Wish You và Twinkle đều khớp 100 % với 6 bản độc lập.
- `python studio.py discover "<tên>"` (Wikimedia Commons, bản 0.1) vẫn giữ.

## Thêm một bài mới

1. Tạo `songs/<slug>/score.musicxml` (chép từ sheet bằng MuseScore hoặc script như `tools/transcribe_wwy.py`).
2. Chạy `crosscheck` để so với bản PD/CC0 khác; sửa đến khi khớp.
3. Viết `songs/<slug>/song.json`: tempo + lý do, form, giọng từng đoạn, nguồn và tình trạng bản quyền
   (`composition`, `lyrics`, `score_edition`). Xem hai bài mẫu.
4. `python studio.py render songs/<slug>`. Đọc `qa_report.json`; nghe `final.mp3` trước khi đăng.

## Bản quyền

- Chỉ dùng giai điệu và lời đã hết bảo hộ (ghi tác giả, năm, bằng chứng trong `song.json`), hoặc lời mới do kênh tự viết.
- Bản phối do hệ thống tạo từ hợp âm; nhạc cụ tổng hợp bằng code. Mô hình giọng: chỉ những giọng có dữ liệu Public domain/CC0/CC BY
  (CC BY phải ghi nguồn; `license.json` có sẵn dòng `credits_for_description`).
- `license.json` là bằng chứng tự động, **không phải tư vấn pháp lý**; mục `human_signoff` để người duyệt ký.
- Bài public domain vẫn có thể trùng Content ID với bản thu của người khác; giữ lại toàn bộ file dự án để khiếu nại.

## Lệnh cũ (bản 0.1, chỉ cần thư viện chuẩn)

```sh
python studio.py lock examples/first_phrase.musicxml --bpm 120 --out output
python studio.py verify output/locked.json output/locked.json
python studio.py rights-check examples/rights.json     # mẫu rỗng phải báo lỗi
```

## Hướng phát triển tiếp

- Giọng hát tự nhiên hơn: DiffSinger/OpenUtau voicebank có giấy phép thương mại, giữ nguyên lớp QA hiện tại.
- Tiếng Việt rõ lời hơn: voicebank hát tiếng Việt, hoặc thu giọng người thật có hợp đồng.
- Đọc sheet ảnh/PDF tự động (Audiveris OMR) thay cho chép tay.
