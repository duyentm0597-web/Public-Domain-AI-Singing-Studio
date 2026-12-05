# Public-Domain-AI-Singing-Studio

MVP 0.1 — Score-first, không dùng text-to-music để tái sáng tác bài có sẵn. Dự án dành cho sản xuất nhạc thiếu nhi Bob & Ana và các bài hát được phép khai thác thương mại.

## Chạy thử (Python 3.10+, không cần pip)

```sh
python -m unittest discover -s tests -v
python studio.py lock examples/first_phrase.musicxml --bpm 120 --out output
python studio.py verify output/locked.json output/locked.json
python studio.py discover "We Wish You a Merry Christmas"
python studio.py rights-check examples/rights.json
```

120 BPM chỉ là thông số thử nghiệm, không phải tempo được ghi trên ảnh. Ví dụ chép tay hai ô nhịp đầu của ảnh người dùng, chưa phải toàn bài. `rights-check` với mẫu rỗng phải báo lỗi. `discover` cần internet; truy vấn API Commons chưa được thử trực tiếp. Kết quả chỉ là ứng viên tìm kiếm, không tự xác nhận bản quyền, không tự tải tệp.

## Chức năng hiện có

- Tìm ứng viên sheet trên Wikimedia Commons và trả về URL, giấy phép do nguồn báo cáo, trạng thái REVIEW_REQUIRED.
- Đọc MusicXML score-partwise không nén, một bè đơn âm được chọn, lời theo số verse, hợp âm dưới dạng XML, dấu luyến, cao độ MIDI, vị trí, trường độ, dấu lặng qua khoảng cách thời gian, tempo và nhịp.
- Kiểm tra độ dài ô nhịp, yêu cầu tempo bắt đầu; từ chối cấu trúc chưa hỗ trợ như repeat, tie, bè chồng, grace note, navigation, chuyển giọng nhạc cụ; cần chuẩn hóa và duyệt bằng trình sửa sheet trước.
- Xuất JSON khóa SHA-256 và MIDI giai điệu đơn âm. MIDI chưa có nhạc đệm/hợp âm/giọng hát, không biểu diễn dấu luyến như audio; dữ liệu khóa lưu dấu luyến. Verify chỉ so sánh dữ liệu score, không so âm thanh.
- Cổng kiểm tra hồ sơ quyền sử dụng: composition, lyrics, score_edition, arrangement, voice_model, instrument_samples. Mỗi mục cần status APPROVED, license, evidence, reviewer, territories. Đây chỉ là kiểm tra có khai báo, không phải chứng nhận pháp lý hay xác thực nguồn.

## Thiết kế pipeline hoàn chỉnh (chưa tích hợp)

1. Tìm bài hát nổi tiếng bằng truy vấn theo tên, chủ đề, ngôn ngữ; đối chiếu các nguồn mở có giấy phép từng mục. Không thu thập hàng loạt khi nguồn không cho phép. Ưu tiên MusicXML, sau đó MIDI + lyrics có căn chỉnh, cuối cùng PDF/ảnh.
2. OMR: Audiveris nhận dạng PDF/JPG/PNG → MusicXML. Bật nhận dạng lyrics/chord; kiểm tra bằng mắt với sheet gốc. Có thể cần đảo màu ảnh nền đen, tách hệ khuông và sửa nhầm nốt. Dùng MuseScore để sửa, giải repeat/ending, tie, dấu lặng, pickup. Không tự đoán tempo không có trong sheet; dùng bản tham chiếu hợp pháp hoặc lựa chọn rõ ràng.
3. Khóa score đã duyệt; lưu nguồn, hash, tempo map, từng nốt và âm tiết, hòa âm và cấu trúc. Không transpose, thêm nốt, swing, đổi tempo hay luyến láy ngoài sheet.
4. Chuyển MusicXML thành USTX bằng xml2ustx, kiểm tra thủ công alignment của lời, phonemes, melisma, verse, rest; render bằng OpenUtau + DiffSinger voicebank tương thích. Không dùng text-to-music cho melody lock. Tắt pitch deviations/vibrato tự thêm khi backend cho phép, giữ dấu luyến được ghi. Nếu voicebank không phù hợp âm vực hoặc ngôn ngữ, chặn xuất và đổi voicebank, không tự transpose. Với tiếng Việt cần voicebank/phonemizer hỗ trợ thực tế, kiểm tra thanh điệu và phát âm.
5. Voice registry: giọng nam, nữ, giọng trẻ em tổng hợp được cấp phép, song ca, hợp xướng. Mỗi voice cần id, ngôn ngữ, phonemizer, model, license, URL chứng cứ, phạm vi âm vực, đồng ý sử dụng nếu là giọng thật, quyền thương mại. Không tự tải/clone giọng trẻ em hoặc nghệ sĩ khi chưa có quyền. Choir cần score từng bè đã duyệt hoặc hòa âm mới được phép, không thay đổi bè giai điệu chính.
6. Nhạc đệm: giữ nguyên bản phối nếu có score đầy đủ đã được cấp phép; hoặc phối mới dựa trên hợp âm sheet, đánh dấu rõ không phải phối gốc. MuseScore/FluidSynth cho MIDI nhạc cụ với SoundFont có giấy phép; trộn vocal + nhạc đệm bằng FFmpeg. Không giả định sheet một bè chứa toàn bộ arrangement.
7. QA âm thanh: dùng RMVPE hoặc pitch tracker và forced alignment để đo sai nốt, sai timing, lời sai, BPM, trường độ; kiểm tra nốt thừa, luyến ngoài score. Ngưỡng thử nghiệm pitch median ±35 cents, onset ±50 ms, BPM ±0.5%, sau đó nghe duyệt. Không gọi chính xác 100% chỉ vì hash MIDI trùng. Chặn nếu sai hoặc nguồn chưa duyệt; không tự đăng tải.
8. Xuất vocal.wav, instrumental.wav, final.wav, final.mp3, MIDI, USTX, MusicXML, lyrics timing, QA và provenance manifest; lưu toàn bộ bằng chứng quyền thương mại để sử dụng YouTube/Facebook/TikTok.

## Nguồn và engine tham chiếu

- https://commons.wikimedia.org/ — tìm ứng viên file mở, duyệt quyền riêng từng file.
- https://www.mutopiaproject.org/ — PDF/MIDI/LilyPond; xem license từng edition.
- https://imslp.org/wiki/public_domain — kiểm tra theo lãnh thổ, không mặc định mọi file dùng được.
- https://github.com/Audiveris/audiveris — OMR.
- https://github.com/kryspetrie/xml2ustx — bridge MusicXML/USTX.
- https://github.com/openutau/OpenUtau — chỉnh sửa và tổng hợp giọng hát.
- https://github.com/openvpi/DiffSinger — singing synthesis.
- https://github.com/musescore/MuseScore — editor.
- https://github.com/FluidSynth/fluidsynth — nhạc đệm MIDI.
- https://github.com/yxlllc/RMVPE — kiểm tra cao độ.
- https://github.com/FFmpeg/FFmpeg — mix/export.

Mỗi repo/voicebank/SoundFont cần kiểm tra điều khoản riêng. Không phân phối model, sample, sheet thương mại hoặc bản thu của bên thứ ba trong MVP này. Bài hát truyền thống có thể hết quyền phần giai điệu nhưng lời, bản phối, edition hoặc recording mới vẫn có quyền. Không đảm bảo tránh mọi claim tự động của nền tảng.

## Đưa lên GitHub

Tạo repo trống (private đề xuất) tên Public-Domain-AI-Singing-Studio ở https://github.com/new, giải nén rồi chạy:

```sh
git init -b main
git add .
git commit -m "Initial score-first prototype"
git remote add origin https://github.com/YOUR_ACCOUNT/Public-Domain-AI-Singing-Studio.git
git push -u origin main
```

Chưa tích hợp OMR, render vocal, nhạc đệm, download tự động và QA âm thanh trong bản 0.1. Kiểm thử hiện có chỉ là unit test dữ liệu score.
