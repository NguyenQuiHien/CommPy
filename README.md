# Chạy và Mô phỏng Dự án

Dự án này chứa mã nguồn, các module và môi trường kiểm tra nhằm mục đích mô phỏng và xác minh thiết kế. Tài liệu này sẽ cung cấp các bước chi tiết để thiết lập môi trường, lấy dữ liệu và sinh lại các kết quả.

## 1. Yêu cầu & Cài đặt (Cách cài đặt)

Để chạy dự án, ta cần cài đặt các công cụ sau trên hệ thống:

*   **Phần mềm mô phỏng**: Visual Studio Code (Hoặc bất kỳ phần mềm nào có khả năng mô phỏng và đọc được ngôn ngữ Python)
*   **Môi trường chạy kịch bản (Scripting)**: Python 3.8+.
*   **Thư viện cần thiết**: numpy, scipy, matplotlib, nose, sympy, scikit.commpy
Cài đặt qua lệnh `pip`:
    ```
    pip install numpy matplotlib ...
    ```
*   **Lấy mã nguồn dự án**:
    ```
    git clone <URL_repository_của_bạn>
    cd <thư_mục_dự_án>
    ```
    **Hoặc dùng tính năng Source Control của VSC**
    **Chạy file setup.py để tạo môi trường làm việc**

## 2. Nguồn dữ liệu (Dữ liệu dùng ở đâu)

Tất cả dữ liệu phục vụ cho việc kiểm tra và mô phỏng được tổ chức theo cấu trúc sau:

*   **Dữ liệu đầu vào (Input Vectors/Stimulus)**: Nằm trong thư mục `data/inputs/`. Các file dạng `.txt` hoặc `.csv` chứa các vector kiểm tra (test vectors) sẽ được nạp trực tiếp vào Testbench trong quá trình mô phỏng.
*   **Dữ liệu cấu hình (Config files)**: Nằm trong thư mục `config/`. Chứa các thông số thiết lập môi trường (như tần số xung nhịp, độ trễ, hệ số mô phỏng).
*   **Dữ liệu đầu ra (Output Logs)**: Sau khi chạy, kết quả sẽ tự động được ghi và lưu trữ tại thư mục `data/outputs/`.
*   **Dữ liệu hình ảnh (Image)**: Được lưu trong thư mục results.

## 3. Hướng dẫn thực thi (Cách chạy)

**Sau khi có code để chạy mô phỏng và sinh kết quả, ta bấm nút Play của VSC hoặc gõ trên terminal lệnh python run_all_experiment.py**
Lưu ý: mất khoảng 2-3 phút để thực thi chương trình, lâu hơn nếu tăng số bit mô phỏng.
Sau khi chạy xong, kết quả sẽ hiển thị trên terminal, đồng thời cũng sinh ra một đồ thị BER và SNR.


## 4. Đánh giá và Sinh lại kết quả (Cách sinh lại kết quả)
Mỗi lần cần chạy lại chương trình hay sau khi thay đổi thông số đo, chỉ cần nhấn nút Play để chạy lại chương trình và kết quả sẽ tự động sinh lại.


