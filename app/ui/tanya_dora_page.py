"""Tanya DORA local research assistant page."""

from __future__ import annotations

import json
import re
import socket
import threading
import weakref
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from PySide6.QtCore import (
    QEvent, QObject, QPoint, QSettings, Qt, QThread, QTimer, QPropertyAnimation,
    QEasingCurve, Signal, Slot,
)
from PySide6.QtGui import QColor, QIcon, QKeySequence, QShortcut
import shiboken6
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.ai.dataset_summary import format_summary_text, summarize_dataframe
from app.ai.conversation_store import (
    ConversationMessage,
    ConversationStore,
    ConversationStoreError,
)
from app.ai.knowledge_base import DoraKnowledgeBase
from app.ai.llm_manager import OllamaLLMManager, OllamaStatus
from app.ai.model_registry import LocalModel
from app.ai.model_versioning import ModelVersionStore
from app.ai.rag_pipeline import RAGPipeline, RAGResponse
from app.ai.tool_calling import ToolExecution, build_dora_tool_registry
from app.ui.scale import logical_width, ui_px


SUMMARY_REQUEST_TEXT = "Rangkum dataset yang sedang aktif."
SUMMARY_AGENT_INSTRUCTION = (
    "Permintaan ini adalah ringkasan dataset. Panggil tool summarize_dataset terlebih dahulu, "
    "lalu susun ringkasan sesuai panduan RANGKUMAN DATASET memakai angka dari hasil tool saja."
)
LOCAL_SUMMARY_MODEL = "ringkasan-lokal"
NO_DATASET_ANSWER = (
    "Belum ada dataset aktif. Unggah dataset lewat menu Dataset terlebih dahulu, "
    "lalu tekan Rangkum dataset lagi."
)


def _local_test_answer(question: str) -> str:
    """Return a canned, clearly identified response for offline chat testing."""
    normalized = re.sub(r"[^a-z0-9]+", " ", str(question or "").casefold()).strip()
    terms = set(normalized.split())

    if any(
        phrase in normalized
        for phrase in (
            "siapa pembuatmu",
            "siapa pembuat kamu",
            "siapa yang membuatmu",
            "siapa yang membuat kamu",
            "siapa penciptamu",
            "siapa pembuat dora",
        )
    ):
        return "Saya Tanya DORA, asisten data yang dibuat oleh Prof. Muis."
    if "eda" in terms or any(term in normalized for term in ("exploratory data analysis", "analisis eksplorasi")):
        return (
            "EDA adalah eksplorasi awal untuk memahami bentuk dan kualitas data. Biasanya kita "
            "memeriksa tipe kolom, distribusi, nilai kosong, duplikat, nilai ekstrem, dan hubungan "
            "antarvariabel. EDA membantu membentuk pertanyaan lanjutan, tetapi pola awal belum "
            "membuktikan sebab-akibat."
        )
    if any(term in normalized for term in ("mean", "rata rata", "median", "nilai tengah", "modus")):
        return (
            "Mean adalah rata-rata semua nilai, median adalah nilai tengah setelah data diurutkan, "
            "dan modus adalah nilai yang paling sering muncul. Mean peka terhadap nilai ekstrem; "
            "median sering lebih tahan terhadapnya. Pilih ringkasan sesuai bentuk data dan pertanyaan."
        )
    if any(term in normalized for term in ("korelasi", "correlation", "sebab akibat", "kausalitas")):
        return (
            "Korelasi menunjukkan dua variabel memiliki keterkaitan statistik, tetapi tidak "
            "membuktikan sebab-akibat. Faktor ketiga atau kebetulan dapat menjelaskan hubungan; "
            "klaim kausal memerlukan rancangan dan analisis yang mendukungnya."
        )
    if any(term in normalized for term in ("analitik deskriptif", "analitik diagnostik", "analitik prediktif", "analitik preskriptif")):
        return (
            "Analitik deskriptif merangkum apa yang terjadi; diagnostik mencari kemungkinan alasan; "
            "prediktif memperkirakan hasil yang belum diketahui; preskriptif membandingkan tindakan "
            "yang mungkin. Prediksi tidak otomatis menjelaskan sebab."
        )
    if any(term in normalized for term in ("tahapan data science", "alur data science", "workflow data science")):
        return (
            "Alur data science biasanya dimulai dari merumuskan masalah dan pertanyaan, memahami "
            "sumber serta variabel, memuat dan memeriksa kualitas data, membersihkan dengan alasan "
            "yang jelas, melakukan EDA, menganalisis, mengevaluasi hasil, lalu menyampaikan temuan "
            "beserta batasannya. Tahapannya dapat berulang saat ditemukan hal baru."
        )
    if any(term in normalized for term in ("populasi", "sampel", "sampling bias", "bias sampel")):
        return (
            "Populasi adalah seluruh kelompok sasaran, sedangkan sampel adalah bagian yang diamati. "
            "Jika pemilihan sampel tidak mewakili populasi, kesimpulan dapat bias. Ukuran sampel "
            "yang besar saja tidak menjamin keterwakilan."
        )
    if any(term in normalized for term in ("grafik", "visualisasi", "histogram", "boxplot", "scatter plot", "bar chart")):
        return (
            "Pilih grafik berdasarkan pertanyaan: histogram untuk distribusi angka, boxplot untuk "
            "sebaran dan nilai ekstrem, scatter plot untuk hubungan dua variabel numerik, bar chart "
            "untuk membandingkan kategori, dan line chart untuk pola dari waktu ke waktu."
        )
    if any(term in normalized for term in ("etika data", "privasi data", "bias data", "data pribadi")):
        return (
            "Analisis data yang bertanggung jawab menjaga privasi dan izin penggunaan, mengumpulkan "
            "data secukupnya, memeriksa bias serta dampaknya pada kelompok berbeda, dan menjelaskan "
            "batasan hasil dengan jujur."
        )
    if any(term in normalized for term in ("data science dan data analytics", "data science vs data analytics", "beda data science", "perbedaan data science")):
        return (
            "Data science adalah bidang luas yang merumuskan masalah dan memakai data untuk "
            "menghasilkan bukti atau keputusan. Data analytics biasanya lebih berfokus pada "
            "pemeriksaan dan komunikasi temuan. Keduanya tumpang tindih dan dapat memakai "
            "statistika, pemrograman, serta visualisasi."
        )
    if any(term in normalized for term in ("data engineering", "data engineer")):
        return (
            "Data engineering membangun dan merawat alur, penyimpanan, serta infrastruktur agar "
            "data tersedia dan dapat dipercaya. Data science memakai data itu untuk menjawab "
            "pertanyaan melalui eksplorasi, statistika, eksperimen, atau model. Dalam praktiknya "
            "keduanya sering bekerja bersama."
        )
    if any(term in normalized for term in ("kualitas data", "data quality", "data bersih", "membersihkan data")):
        return (
            "Periksa kualitas data dari sisi akurasi, kelengkapan, konsistensi, keunikan, validitas, "
            "dan ketepatan waktu. Pastikan satuan, tipe, rentang, kategori, serta definisi kolom "
            "sesuai sumbernya. Catat setiap perubahan dan jangan menghapus nilai hanya karena tampak ekstrem."
        )
    if any(term in normalized for term in ("nominal", "ordinal", "skala interval", "skala rasio")):
        return (
            "Nominal adalah kategori tanpa urutan; ordinal punya urutan tetapi jaraknya belum tentu "
            "sama; interval punya jarak bermakna tanpa nol absolut; rasio punya nol absolut. "
            "Contohnya jenis produk, tingkat kepuasan, suhu Celsius, dan berat."
        )
    if any(term in normalized for term in ("data primer", "data sekunder", "sumber data")):
        return (
            "Data primer dikumpulkan langsung untuk pertanyaan yang sedang diteliti; data sekunder "
            "sudah dikumpulkan sebelumnya, sering kali untuk tujuan lain. Untuk keduanya, periksa "
            "metode pengumpulan, cakupan, periode, definisi variabel, izin, dan kemungkinan bias."
        )
    if any(term in normalized for term in ("data deskriptif", "statistik deskriptif", "statistik inferensial", "inferensial")):
        return (
            "Statistik deskriptif merangkum data yang diamati, misalnya mean atau distribusi. "
            "Statistik inferensial memakai sampel untuk memperkirakan atau menguji klaim tentang "
            "populasi, sehingga hasilnya membawa ketidakpastian dan bergantung pada asumsi serta rancangan sampel."
        )
    if any(term in normalized for term in ("p value", "nilai p", "p-value")):
        return (
            "P-value adalah peluang mendapatkan hasil setidaknya se-ekstrem yang diamati jika "
            "hipotesis nol dan asumsi uji berlaku. P-value bukan peluang hipotesis nol benar dan "
            "bukan ukuran besar atau pentingnya efek."
        )
    if any(term in normalized for term in ("interval kepercayaan", "confidence interval")):
        return (
            "Interval kepercayaan menunjukkan ketidakpastian estimasi. Dalam tafsir frequentist "
            "95 persen, jika prosedur pengambilan sampel diulang berkali-kali, sekitar 95 persen "
            "interval yang terbentuk akan mencakup parameter sebenarnya, dengan asumsi metode terpenuhi."
        )
    if any(term in normalized for term in ("hipotesis nol", "uji hipotesis", "hipotesis alternatif")):
        return (
            "Uji hipotesis membandingkan hipotesis nol dengan alternatif menggunakan data dan "
            "asumsi tertentu. Tentukan pertanyaan, variabel, rancangan, dan metode sebelum melihat "
            "hasil; laporkan ukuran efek serta ketidakpastian, bukan hanya keputusan signifikan/tidak."
        )
    if any(term in normalized for term in ("simpangan baku", "standar deviasi", "varians", "variance", "iqr", "kuartil")):
        return (
            "Varians dan simpangan baku merangkum sebaran nilai di sekitar mean dan peka terhadap "
            "nilai ekstrem. IQR adalah rentang dari kuartil pertama hingga ketiga dan merangkum "
            "50 persen data tengah; kuantil membantu melihat posisi relatif nilai."
        )
    if any(term in normalized for term in ("unit analisis", "satu baris", "observasi")):
        return (
            "Unit analisis menjelaskan apa yang diwakili satu observasi: misalnya satu orang, "
            "transaksi, produk, atau hari. Pastikan unit, periode, dan definisi variabel konsisten "
            "sebelum menghitung agar tidak mencampur tingkat data yang berbeda."
        )
    if any(term in normalized for term in ("data reproducible", "reproducibility", "reproducible", "analisis dapat diulang")):
        return (
            "Analisis yang dapat diulang mencatat sumber dan versi data, definisi variabel, langkah "
            "pembersihan, metode, parameter, asumsi, dan kode yang relevan. Dokumentasi membantu "
            "orang lain memahami bagaimana hasil diperoleh tanpa membuka data pribadi."
        )
    if any(term in normalized for term in ("supervised learning", "unsupervised learning", "supervised dan unsupervised")):
        return (
            "Supervised learning belajar dari contoh berlabel/bertarget, seperti klasifikasi dan "
            "regresi. Unsupervised learning mencari struktur tanpa target, seperti clustering. "
            "Pilih berdasarkan pertanyaan dan apakah label yang benar tersedia."
        )
    if any(term in normalized for term in ("semi supervised", "semi supervised learning", "self supervised", "reinforcement learning")):
        return (
            "Semi-supervised learning memakai sedikit data berlabel bersama banyak data tanpa label. "
            "Self-supervised learning membentuk target pelatihan dari data itu sendiri. "
            "Reinforcement learning belajar dari tindakan, reward, dan konsekuensinya."
        )
    if any(term in normalized for term in ("train validation test", "train test split", "data train", "data validation", "data test", "pembagian data")):
        return (
            "Data train dipakai untuk belajar parameter; validation atau cross-validation membantu "
            "memilih konfigurasi; test akhir mengukur kinerja pada data yang belum dipakai untuk "
            "keputusan. Jangan terus menyetel model berdasarkan hasil test."
        )
    if any(term in normalized for term in ("overfitting", "overfit", "underfitting", "underfit")):
        return (
            "Overfitting berarti model terlalu menyesuaikan diri pada data latih dan kurang baik "
            "pada data baru; underfitting berarti model belum menangkap pola yang relevan. "
            "Bandingkan train dengan validasi dan periksa kebocoran serta cara split."
        )
    if any(term in normalized for term in ("cross validation", "cross-validation", "validasi silang")):
        return (
            "Cross-validation membagi data latih menjadi beberapa fold; model dilatih dan dinilai "
            "bergantian agar pemilihan konfigurasi tidak bergantung pada satu split saja. "
            "Preprocessing harus dipelajari di dalam tiap fold."
        )
    if any(term in normalized for term in ("data leakage", "kebocoran data", "leakage")):
        return (
            "Data leakage terjadi saat model mendapat informasi yang tidak akan tersedia saat "
            "prediksi nyata, misalnya target masuk sebagai fitur atau preprocessing dihitung dari "
            "seluruh data sebelum split. Pisahkan data lebih dulu dan pelajari transformasi dari train saja."
        )
    if any(term in normalized for term in ("accuracy", "precision", "recall", "f1 score", "f1")):
        return (
            "Accuracy adalah proporsi prediksi benar; precision menunjukkan seberapa banyak "
            "prediksi positif yang benar; recall menunjukkan berapa banyak kasus positif yang "
            "ditemukan; F1 merangkum precision dan recall. Pilih metrik berdasarkan dampak "
            "false positive dan false negative, terutama saat kelas tidak seimbang."
        )
    if any(term in normalized for term in ("mae", "rmse", "r2", "r squared", "metrik regresi")):
        return (
            "Untuk regresi, MAE merangkum besar kesalahan absolut dalam satuan target; RMSE "
            "memberi penalti lebih besar pada kesalahan besar; R² membandingkan model dengan "
            "baseline mean dan bukan persentase akurasi. Pilih sesuai biaya kesalahan."
        )
    if any(term in normalized for term in ("hyperparameter", "parameter model", "tuning model", "tuning hyperparameter")):
        return (
            "Parameter dipelajari model dari data, sedangkan hyperparameter ditentukan sebelum "
            "atau selama pencarian konfigurasi, misalnya kedalaman pohon. Tuning harus memakai "
            "data validasi atau cross-validation, bukan test akhir."
        )
    if any(term in normalized for term in ("scaling", "standardisasi fitur", "normalisasi fitur", "encoding kategori", "preprocessing machine learning")):
        return (
            "Preprocessing dapat mencakup imputasi nilai kosong, encoding kategori, dan scaling. "
            "Kebutuhannya bergantung pada algoritma: model berbasis jarak/gradien sering sensitif "
            "terhadap skala, sedangkan model berbasis pohon biasanya lebih toleran. Pelajari "
            "transformasi dari data train saja."
        )
    if any(term in normalized for term in ("kelas tidak seimbang", "class imbalance", "imbalanced data")):
        return (
            "Pada kelas tidak seimbang, accuracy bisa menyesatkan. Periksa confusion matrix, "
            "precision, recall, F1, PR-AUC, dan biaya tiap jenis kesalahan. Jika memakai "
            "resampling, lakukan hanya pada bagian train di setiap fold."
        )
    if any(term in normalized for term in ("feature importance", "kepentingan fitur", "pentingnya fitur")):
        return (
            "Feature importance menunjukkan kontribusi prediktif menurut model atau metode "
            "tertentu, bukan bukti sebab-akibat. Fitur yang berkorelasi dapat memengaruhi "
            "pembagiannya; interpretasikan bersama validasi dan pengetahuan bidang."
        )
    if any(term in normalized for term in ("confusion matrix", "matriks kebingungan")):
        return (
            "Confusion matrix merangkum prediksi benar dan salah per kelas: true positive, false "
            "positive, true negative, dan false negative. Dari tabel itu kita dapat membaca "
            "kesalahan model dan menghitung precision, recall, specificity, atau metrik lain."
        )
    if any(term in normalized for term in ("roc auc", "roc-auc", "pr auc", "pr-auc", "area under curve")):
        return (
            "ROC-AUC dan PR-AUC menilai kemampuan model mengurutkan kasus pada berbagai threshold. "
            "PR-AUC sering lebih informatif saat kelas positif jarang. Keduanya tidak otomatis "
            "menentukan threshold operasional; pilih threshold sesuai biaya kesalahan."
        )
    if any(term in normalized for term in ("random forest", "gradient boosting", "boosting", "bagging", "decision tree")):
        return (
            "Decision tree membuat aturan bercabang yang relatif mudah diikuti. Random forest "
            "menggabungkan banyak pohon yang dilatih dengan variasi data/fitur; boosting membangun "
            "model bertahap untuk memperbaiki kesalahan sebelumnya. Bandingkan dengan validasi "
            "yang sama karena tidak ada yang selalu unggul."
        )
    if any(term in normalized for term in ("support vector", "svm", "knn", "k nearest", "naive bayes", "neural network", "jaringan saraf", "deep learning")):
        return (
            "SVM mencari batas pemisah dan dapat sensitif pada skala serta pilihan kernel; KNN "
            "membandingkan jarak dengan tetangga sehingga sensitif pada skala dan dimensi; Naive "
            "Bayes memakai asumsi probabilistik sederhana; jaringan saraf fleksibel tetapi "
            "sering memerlukan lebih banyak data dan komputasi. Pilih berdasarkan data dan validasi."
        )
    if any(term in normalized for term in ("feature engineering", "rekayasa fitur", "membuat fitur")):
        return (
            "Feature engineering membentuk fitur yang lebih berguna, misalnya mengambil bulan "
            "dari tanggal atau menghitung agregasi per pengguna. Pastikan fitur tersedia saat "
            "prediksi dan tidak menggunakan target atau informasi masa depan."
        )
    if any(term in normalized for term in ("regularisasi", "regularization", "l1", "l2", "early stopping")):
        return (
            "Regularisasi membatasi kompleksitas model tertentu untuk membantu mengurangi "
            "overfitting. L1 dapat mendorong sebagian koefisien menjadi nol; L2 mengecilkan "
            "koefisien; early stopping menghentikan pelatihan saat validasi tidak lagi membaik. "
            "Pilih pengaturannya dengan validasi."
        )
    if any(term in normalized for term in ("k means", "kmeans", "dbscan", "hierarchical clustering")):
        return (
            "K-means meminta jumlah cluster dan cocok untuk kelompok yang relatif kompak menurut "
            "jarak yang digunakan. DBSCAN mencari area padat dan dapat menandai noise, tetapi "
            "sensitif pada parameter kepadatan. Hierarchical clustering membentuk struktur "
            "kelompok bertingkat. Tinjau skala dan makna cluster."
        )
    if any(term in normalized for term in ("pca", "principal component analysis", "analisis komponen utama")):
        return (
            "PCA merangkum variasi data ke sejumlah komponen baru. Metode ini dapat membantu "
            "eksplorasi atau reduksi dimensi, tetapi komponen bisa lebih sulit ditafsirkan dan "
            "skala fitur dapat memengaruhi hasil."
        )
    if any(term in normalized for term in ("kalibrasi model", "model calibration", "probabilitas prediksi")):
        return (
            "Model terkalibrasi ketika prediksi probabilitasnya sejalan dengan frekuensi kejadian "
            "pada data sebanding. Kemampuan ranking yang baik tidak otomatis berarti probabilitas "
            "sudah terkalibrasi; periksa pada data validasi yang mewakili penggunaan."
        )
    if any(term in normalized for term in ("data drift", "concept drift", "perubahan distribusi model")):
        return (
            "Data drift adalah perubahan distribusi input dari data saat model dibuat; concept "
            "drift adalah perubahan hubungan input dengan target. Pantau bersama kualitas "
            "prediksi dan dampak operasional—perubahan distribusi saja belum memastikan model gagal."
        )
    if any(term in normalized for term in ("batch prediction", "online prediction", "prediksi batch", "prediksi online")):
        return (
            "Batch prediction menghasilkan banyak prediksi secara berkala. Online prediction "
            "memberi hasil per permintaan dengan latensi rendah. Pilih sesuai volume, kebutuhan "
            "waktu, biaya, dan infrastruktur; keduanya tetap perlu pemantauan."
        )
    if any(term in normalized for term in ("model terbaik", "algoritma terbaik", "model mana yang bagus")):
        return (
            "Tidak ada satu model terbaik untuk semua data. Bandingkan baseline dan kandidat "
            "dengan split serta metrik yang sesuai tujuan, lalu pertimbangkan interpretabilitas, "
            "biaya, asumsi, dan dampak kesalahannya."
        )
    if any(term in normalized for term in ("fitur dora", "fitur apa", "bisa apa", "apa yang bisa kamu", "bantuan", "help")):
        return (
            "DORA dapat membantu memuat dan memeriksa dataset, membuat profil dan statistik, "
            "meninjau missing values, duplikat, dan outlier, melakukan EDA dan visualisasi, "
            "menjalankan uji statistik, menyiapkan machine learning, serta mendukung pencarian "
            "literatur dan pembuatan laporan."
        )
    if any(term in normalized for term in ("format", "jenis file", "tipe file", "bisa diunggah")):
        return (
            "Format dataset yang didukung adalah CSV, TSV, Excel (XLS/XLSX), JSON, JSONL, dan "
            "Parquet, dengan batas unggah yang ditampilkan aplikasi hingga 200 MB. Kolomnya "
            "dapat berisi angka, kategori, tanggal/waktu, atau teks."
        )
    if any(term in normalized for term in ("tipe data", "jenis data", "data numerik", "data kategorikal")):
        return (
            "Tipe data umum dalam dataset meliputi numerik (angka), kategorikal (label atau "
            "kelompok), tanggal/waktu, dan teks. Baris biasanya mewakili observasi, sedangkan "
            "kolom mewakili variabel."
        )
    if any(term in normalized for term in ("target", "fitur machine learning", "fitur dan target")):
        return (
            "Fitur adalah kolom masukan yang dipakai model untuk belajar. Target adalah kolom "
            "yang ingin diprediksi. Jangan ikutkan target sebagai fitur karena dapat menyebabkan "
            "kebocoran data."
        )
    if any(term in normalized for term in ("klasifikasi", "classification")):
        return (
            "Klasifikasi memprediksi kategori atau label, misalnya kelas risiko rendah/tinggi. "
            "Klasifikasi memerlukan kolom target yang berisi label yang ingin diprediksi."
        )
    if any(term in normalized for term in ("regresi", "regression")):
        return (
            "Regresi memprediksi nilai numerik, misalnya harga atau permintaan. Tentukan kolom "
            "angka yang ingin diprediksi sebagai target dan pilih fitur masukan yang relevan."
        )
    if any(term in normalized for term in ("clustering", "klasterisasi")):
        return (
            "Clustering mengelompokkan baris yang memiliki pola mirip tanpa kolom target, "
            "misalnya mengelompokkan pelanggan berdasarkan karakteristiknya."
        )
    if any(term in normalized for term in ("forecasting", "peramalan", "time series", "deret waktu")):
        return (
            "Forecasting memperkirakan nilai pada waktu mendatang berdasarkan data berurutan. "
            "DORA memerlukan kolom target numerik dan kolom tanggal/waktu; pemisahan datanya "
            "mengikuti urutan waktu."
        )
    if any(term in normalized for term in ("outlier", "nilai ekstrem")):
        return (
            "Outlier adalah nilai yang jauh berbeda dari pola sebagian besar data. DORA dapat "
            "menandainya untuk ditinjau; nilai tersebut tidak otomatis dihapus. Periksa konteks "
            "sebelum memutuskan tindakan."
        )
    if any(term in normalized for term in ("missing value", "nilai kosong", "data kosong", "duplikat")):
        return (
            "DORA dapat memeriksa nilai yang hilang dan baris duplikat. Sebelum membersihkan "
            "data, tinjau hasilnya; nilai 0 tidak otomatis dianggap sebagai nilai yang hilang."
        )

    if any(term in normalized for term in ("data science", "data sains", "sains data", "ilmu data")):
        return (
            "Data science menggabungkan statistika, pemrograman, dan pemahaman bidang untuk "
            "menjawab pertanyaan menggunakan data. Alur umumnya mencakup merumuskan masalah, "
            "memahami dan memeriksa data, membersihkan, melakukan EDA, menganalisis, mengevaluasi, "
            "lalu menyampaikan temuan beserta batasannya. Contohnya, sebelum membandingkan penjualan, "
            "periksa periode, nilai kosong, satuan, dan apakah data mewakili semua cabang."
        )
    if any(term in normalized for term in ("tanya dora", "apa itu dora", "dora")):
        return (
            "Saya DORA — Data Overview & Research Assistant, asisten data Anda. "
            "Saya dirancang untuk membantu analisis dataset, mendukung riset akademik, "
            "menjawab pertanyaan seputar data sains dan machine learning, "
            "serta memberikan rekomendasi analisis yang relevan dengan kebutuhan Anda."
        )
    if any(term in normalized for term in ("dataset", "data set")):
        return (
            "Dataset adalah kumpulan data terstruktur yang siap untuk dianalisis. "
            "Setiap baris biasanya merepresentasikan satu observasi, sementara setiap kolom "
            "merepresentasikan variabel seperti usia, tanggal, atau nilai numerik. "
            "Saya dapat membantu Anda memuat, memeriksa kualitas, dan menganalisis dataset."
        )
    if any(term in normalized for term in ("analisis data", "analisa data", "data analysis")):
        return (
            "Analisis data adalah proses sistematis untuk memeriksa, merangkum, dan "
            "menafsirkan data guna menjawab pertanyaan riset. Tahapannya meliputi "
            "pemeriksaan kualitas data, statistik deskriptif, visualisasi, hingga "
            "penarikan kesimpulan yang didukung bukti."
        )
    if "ml" in terms or any(term in normalized for term in ("machine learning", "pembelajaran mesin")):
        return (
            "Machine learning (ML) adalah metode untuk mempelajari pola dari contoh data agar "
            "dapat memprediksi nilai/kategori atau menemukan struktur. Contoh tugasnya mencakup "
            "klasifikasi, regresi, clustering, deteksi anomali, dan forecasting. Pilih task, "
            "target, dan metrik berdasarkan pertanyaan yang ingin dijawab."
        )
    if "kecerdasan buatan" in normalized or "artificial intelligence" in normalized or "ai" in terms:
        return (
            "Kecerdasan buatan (AI) adalah bidang ilmu komputer yang mengembangkan sistem "
            "mampu melakukan tugas yang biasanya memerlukan kecerdasan manusia — seperti "
            "memahami bahasa, mengenali pola, dan membuat prediksi berbasis data."
        )
    if any(term in normalized for term in ("training", "pelatihan model", "melatih model")):
        return (
            "Pelatihan model adalah proses mengoptimalkan parameter model machine learning "
            "menggunakan data latih. Proses ini mencakup pemilihan algoritma, tuning "
            "hyperparameter, dan validasi performa pada data yang belum pernah dilihat model."
        )
    if terms.intersection({"halo", "hai", "hello", "hi"}):
        return (
            "Halo! Saya DORA, asisten data Anda. Saya siap membantu analisis dataset, "
            "menjawab pertanyaan seputar data sains, machine learning, dan riset akademik. "
            "Silakan ajukan pertanyaan Anda."
        )
    return (
        "Pertanyaan Anda telah diterima. Untuk pertanyaan mendalam, saya memerlukan "
        "koneksi ke model AI. Saat ini saya dapat membantu topik: data sains, dataset, "
        "analisis data, machine learning, kecerdasan buatan, dan riset akademik. "
        "Silakan coba salah satu topik tersebut."
    )


class _ModelRefreshThread(QThread):
    completed = Signal(object, object)

    def __init__(self, manager: OllamaLLMManager, parent=None) -> None:
        super().__init__(parent)
        self.manager = manager

    def run(self) -> None:
        base_url = getattr(self.manager, "base_url", None)
        if base_url:
            try:
                endpoint = urlsplit(str(base_url))
                host = endpoint.hostname or "127.0.0.1"
                port = endpoint.port or 11434
                with socket.create_connection((host, port), timeout=0.5):
                    pass
            except (OSError, ValueError):
                status = OllamaStatus(
                    available=False,
                    selected_model=getattr(self.manager, "selected_model", None),
                    installed_model=False,
                    running_model=False,
                    installed_model_count=0,
                    detail="Ollama lokal tidak dapat dijangkau.",
                )
                self.completed.emit((), status)
                return
        status = self.manager.get_status()
        self.completed.emit(self.manager.list_models(), status)


class _ChatThread(QThread):
    delta = Signal(str)
    tool_activity = Signal(str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        knowledge_base: DoraKnowledgeBase,
        manager: OllamaLLMManager,
        *,
        question: str,
        model: str,
        embedding_model: str | None,
        temperature: float,
        history: Sequence[Mapping[str, str]],
        tool_registry,
        include_knowledge_base: bool,
        custom_instructions: str,
        cancel_event: threading.Event,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.knowledge_base = knowledge_base
        self.manager = manager
        self.question = question
        self.model = model
        self.embedding_model = embedding_model
        self.temperature = temperature
        self.history = list(history)
        self.tool_registry = tool_registry
        self.include_knowledge_base = include_knowledge_base
        self.custom_instructions = custom_instructions
        self.cancel_event = cancel_event

    def run(self) -> None:
        try:
            pipeline = RAGPipeline(
                self.knowledge_base,
                self.manager,
                chat_model=self.model,
                embedding_model=self.embedding_model,
                temperature=self.temperature,
                tool_registry=self.tool_registry,
            )
            response = pipeline.answer(
                self.question,
                conversation_history=self.history,
                include_knowledge_base=self.include_knowledge_base,
                allow_general_answers=True,
                custom_instructions=self.custom_instructions,
                on_delta=self.delta.emit,
                on_tool_call=lambda name, _args: self.tool_activity.emit(name),
                cancel_event=self.cancel_event,
            )
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.completed.emit(response)


class _DatasetSummaryThread(QThread):
    """Compute the deterministic dataset summary off the UI thread (no LLM)."""

    completed = Signal(str)
    failed = Signal(str)

    def __init__(self, dataframe, name: str | None, parent=None) -> None:
        super().__init__(parent)
        self.dataframe = dataframe
        self.name = name

    def run(self) -> None:
        try:
            text = format_summary_text(summarize_dataframe(self.dataframe, self.name))
        except Exception as error:
            self.failed.emit(str(error) or error.__class__.__name__)
        else:
            self.completed.emit(text)


class _ParentResizeWatcher(QObject):
    """Calls ``callback`` whenever the watched parent widget is resized."""

    def __init__(self, parent, callback) -> None:
        super().__init__(parent)
        self._callback = callback

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Resize:
            self._callback()
        return False


class TanyaDoraPage(QWidget):
    """A local-only chat workspace grounded in the Dora Knowledge Base."""

    TEMPORARY_CONVERSATIONS_SETTING = "tanya_dora/temporary_conversation_ids"

    def __init__(
        self,
        *,
        conversation_store: ConversationStore | None = None,
        knowledge_base: DoraKnowledgeBase | None = None,
        llm_manager: OllamaLLMManager | None = None,
        model_version_store: ModelVersionStore | None = None,
        tool_context_provider=None,
        compact_mode: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("tanyaDoraPage")
        self.compact_mode = bool(compact_mode)
        self.setProperty("compactMode", self.compact_mode)
        self.conversation_store = conversation_store or ConversationStore()
        self.knowledge_base = knowledge_base or DoraKnowledgeBase()
        self.llm_manager = llm_manager or OllamaLLMManager()
        self.model_version_store = model_version_store or ModelVersionStore()
        self._settings = QSettings("DORA", "Dataset Research")
        self._owns_manager = llm_manager is None
        self.tool_context_provider = tool_context_provider
        self._model_thread: _ModelRefreshThread | None = None
        self._chat_thread: _ChatThread | None = None
        self._cancel_event: threading.Event | None = None
        self._active_conversation_id: str | None = None
        self._temporary_conversation_ids: set[str] = set()
        self._is_shutting_down = False
        self._shutdown_complete = False
        self._remove_stale_temporary_conversations()
        self._current_models: tuple[LocalModel, ...] = ()
        self._streaming_text = ""
        self._streaming_started = False
        self._last_response: RAGResponse | None = None
        self.message_list_layout = None
        self.message_list_host = None
        # Typing indicator state (local-mode delay animation)
        self._drag_pos: "QPoint | None" = None
        self._typing_timer: QTimer | None = None
        self._typing_dot_timer: QTimer | None = None
        self._typing_dot_frame: int = 0
        self._typing_bubble: QWidget | None = None
        self._pending_local_answer: str | None = None
        self._pending_conversation_id: str | None = None
        self._summary_thread: _DatasetSummaryThread | None = None
        self._next_turn_instructions = ""
        self._build_ui()
        if self.compact_mode and self.parentWidget() is not None:
            # A dedicated watcher: the page's own eventFilter was never called
            # for the parent's resize, which left the chat cut off in smaller windows.
            self._parent_watcher = _ParentResizeWatcher(
                self.parentWidget(), self._position_compact_overlay
            )
            self.parentWidget().installEventFilter(self._parent_watcher)
            self._position_compact_overlay()
            QTimer.singleShot(0, self._position_compact_overlay)
        self._load_conversations()
        self._initialize_local_test_mode()
        application = QApplication.instance()
        if application is not None:
            application.aboutToQuit.connect(lambda: self.shutdown())

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(
            ui_px(12) if self.compact_mode else ui_px(26),
            ui_px(10) if self.compact_mode else ui_px(18),
            ui_px(12) if self.compact_mode else ui_px(26),
            ui_px(12) if self.compact_mode else ui_px(24),
        )
        root.setSpacing(ui_px(8) if self.compact_mode else ui_px(14))

        header = QHBoxLayout()
        header.setSpacing(ui_px(10))
        if self.compact_mode:
            self.avatar_label = QLabel()
            self.avatar_label.setObjectName("tanyaDoraAvatar")
            self.avatar_label.setFixedSize(ui_px(42), ui_px(42))
            avatar_path = Path(__file__).resolve().parent / "assets" / "icons" / "dora-robot-avatar.svg"
            self.avatar_label.setPixmap(QIcon(str(avatar_path)).pixmap(ui_px(34), ui_px(34)))
            self.avatar_label.setAlignment(Qt.AlignCenter)
            self.avatar_label.setAccessibleName("Logo robot Tanya DORA")
            header.addWidget(self.avatar_label)
        title_block = QVBoxLayout()
        title_block.setSpacing(ui_px(3))
        title = QLabel("Tanya DORA")
        title.setObjectName("tanyaDoraTitle")
        subtitle = QLabel("Uji chat lokal; tanpa Ollama tersedia balasan contoh")
        subtitle.setObjectName("tanyaDoraSubtitle")
        title_block.addWidget(title)
        if not self.compact_mode:
            title_block.addWidget(subtitle)
        header.addLayout(title_block, 1)

        self.model_status = QLabel("Mode uji lokal siap")
        self.model_status.setObjectName("tanyaDoraStatus")
        self.model_status.setProperty("state", "pending")
        self.model_status.setWordWrap(True)
        self.model_status.setMinimumWidth(ui_px(160))
        if not self.compact_mode:
            header.addWidget(self.model_status, 0, Qt.AlignRight | Qt.AlignVCenter)
        else:
            self.model_status.hide()
        self.settings_toggle_button = QPushButton("Tutup pengaturan")
        self.settings_toggle_button.setObjectName("tanyaDoraSettingsToggle")
        if self.compact_mode:
            self.settings_toggle_button.setText("⋯")
            self.settings_toggle_button.setObjectName("tanyaDoraMenuButton")
            self.settings_toggle_button.setAccessibleName("Riwayat dan pengaturan chat")
            self.settings_toggle_button.setToolTip("Riwayat dan pengaturan chat")
            self.settings_toggle_button.setFixedSize(ui_px(38), ui_px(38))
            self.settings_toggle_button.clicked.connect(
                lambda _checked=False: self._show_compact_menu()
            )
        else:
            self.settings_toggle_button.setCheckable(True)
            self.settings_toggle_button.setChecked(True)
            self.settings_toggle_button.toggled.connect(
                lambda expanded: self._toggle_settings_panel(expanded)
            )
        header.addWidget(self.settings_toggle_button)
        if self.compact_mode:
            self.header_new_conversation_button = QPushButton("+")
            self.header_new_conversation_button.setObjectName("tanyaDoraHeaderButton")
            self.header_new_conversation_button.setAccessibleName("Percakapan baru")
            self.header_new_conversation_button.setToolTip("Percakapan baru")
            self.header_new_conversation_button.clicked.connect(
                lambda _checked=False: self._new_conversation()
            )
            header.addWidget(self.header_new_conversation_button)
            self.close_overlay_button = QPushButton("×")
            self.close_overlay_button.setObjectName("tanyaDoraCloseButton")
            self.close_overlay_button.setAccessibleName("Tutup chat Tanya DORA")
            self.close_overlay_button.setToolTip("Tutup chat")
            self.close_overlay_button.clicked.connect(
                lambda _checked=False: self._close_compact_overlay()
            )
            header.addWidget(self.close_overlay_button)
        root.addLayout(header)

        # Thin separator line below header in compact mode
        if self.compact_mode:
            sep = QFrame()
            sep.setObjectName("tanyaDoraHeaderSep")
            sep.setFrameShape(QFrame.HLine)
            sep.setFixedHeight(1)
            root.addWidget(sep)

        controls = QFrame()
        controls.setObjectName("tanyaDoraControls")
        self.settings_panel = controls
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(ui_px(14), ui_px(12), ui_px(14), ui_px(12))
        controls_layout.setSpacing(ui_px(9))

        model_row = QHBoxLayout()
        model_row.setSpacing(ui_px(9))

        model_label = QLabel("Model lokal")
        model_label.setObjectName("tanyaDoraFieldLabel")
        model_row.addWidget(model_label)
        self.model_combo = QComboBox()
        self.model_combo.setObjectName("tanyaDoraModelCombo")
        self.model_combo.setMinimumWidth(ui_px(260))
        self.model_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.model_combo.currentIndexChanged.connect(
            lambda index: self._on_model_changed(index)
        )
        model_row.addWidget(self.model_combo, 1)

        temperature_label = QLabel("Temperature")
        temperature_label.setObjectName("tanyaDoraFieldLabel")
        model_row.addWidget(temperature_label)
        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setObjectName("tanyaDoraTemperature")
        self.temperature_spin.setRange(0.0, 2.0)
        self.temperature_spin.setSingleStep(0.1)
        self.temperature_spin.setDecimals(1)
        self.temperature_spin.setValue(float(self._settings.value("tanya_dora/temperature", 0.2)))
        self.temperature_spin.setFixedWidth(ui_px(82))
        model_row.addWidget(self.temperature_spin)

        self.refresh_button = QPushButton("Perbarui model")
        self.refresh_button.setObjectName("secondaryButton")
        self.refresh_button.setToolTip("Periksa model yang sudah terpasang di Ollama lokal")
        self.refresh_button.clicked.connect(
            lambda _checked=False: self._refresh_models()
        )
        model_row.addWidget(self.refresh_button)
        controls_layout.addLayout(model_row)

        source_row = QHBoxLayout()
        source_row.setSpacing(ui_px(9))
        self.include_dkb_checkbox = QCheckBox("Sertakan dokumen lokal DKB sebagai konteks")
        self.include_dkb_checkbox.setObjectName("tanyaDoraIncludeDkb")
        self.include_dkb_checkbox.setChecked(
            self._settings.value("tanya_dora/include_dkb", False, type=bool)
        )
        self.include_dkb_checkbox.toggled.connect(
            lambda enabled: self._on_dkb_setting_changed(enabled)
        )
        source_row.addWidget(self.include_dkb_checkbox)

        embedding_label = QLabel("Embedding")
        embedding_label.setObjectName("tanyaDoraFieldLabel")
        source_row.addWidget(embedding_label)
        self.embedding_combo = QComboBox()
        self.embedding_combo.setObjectName("tanyaDoraEmbeddingCombo")
        self.embedding_combo.setMinimumWidth(ui_px(168))
        self.embedding_combo.setToolTip(
            "Pilih model embedding Ollama yang memang mendukung /api/embed. "
            "Tanpa pilihan, Tanya DORA memakai pencarian keyword FTS5."
        )
        source_row.addWidget(self.embedding_combo, 1)
        source_row.addStretch(1)
        controls_layout.addLayout(source_row)

        instructions_heading = QLabel("Arahan jawaban")
        instructions_heading.setObjectName("tanyaDoraFieldLabel")
        controls_layout.addWidget(instructions_heading)
        self.instructions_edit = QPlainTextEdit()
        self.instructions_edit.setObjectName("tanyaDoraInstructions")
        self.instructions_edit.setPlaceholderText(
            "Tulis arahan gaya, peran, atau tingkat detail. Pertanyaan yang kamu ajukan tetap bebas."
        )
        self.instructions_edit.setPlainText(
            str(self._settings.value("tanya_dora/instructions", "") or "")
        )
        self.instructions_edit.setFixedHeight(ui_px(76))
        controls_layout.addWidget(self.instructions_edit)

        settings_footer = QHBoxLayout()
        settings_note = QLabel(
            "Jika Ollama belum tersedia, mode uji lokal memberi balasan contoh. Balasan uji bukan hasil AI; tidak ada training atau pencarian online."
        )
        settings_note.setObjectName("tanyaDoraSettingsNote")
        settings_note.setWordWrap(True)
        settings_footer.addWidget(settings_note, 1)
        self.save_settings_button = QPushButton("Simpan pengaturan")
        self.save_settings_button.setObjectName("tanyaDoraSmallButton")
        self.save_settings_button.clicked.connect(
            lambda _checked=False: self._save_chat_settings()
        )
        settings_footer.addWidget(self.save_settings_button)
        controls_layout.addLayout(settings_footer)
        root.addWidget(controls)
        if self.compact_mode:
            controls.hide()
        self.embedding_combo.setEnabled(self.include_dkb_checkbox.isChecked())

        workspace = QSplitter(Qt.Horizontal)
        workspace.setObjectName("tanyaDoraWorkspace")
        workspace.setChildrenCollapsible(False)
        root.addWidget(workspace, 1)

        history_panel = QFrame()
        history_panel.setObjectName("tanyaDoraHistoryPanel")
        self.history_panel = history_panel
        history_panel.setMinimumWidth(ui_px(188))
        history_panel.setMaximumWidth(ui_px(300))
        history_layout = QVBoxLayout(history_panel)
        history_layout.setContentsMargins(ui_px(14), ui_px(14), ui_px(14), ui_px(14))
        history_layout.setSpacing(ui_px(10))
        history_heading = QHBoxLayout()
        history_title = QLabel("Percakapan")
        history_title.setObjectName("tanyaDoraSectionTitle")
        history_heading.addWidget(history_title, 1)
        self.new_conversation_button = QPushButton("+")
        self.new_conversation_button.setObjectName("tanyaDoraIconButton")
        self.new_conversation_button.setAccessibleName("Percakapan baru")
        self.new_conversation_button.setToolTip("Percakapan baru")
        self.new_conversation_button.clicked.connect(
            lambda _checked=False: self._new_conversation()
        )
        history_heading.addWidget(self.new_conversation_button)
        history_layout.addLayout(history_heading)

        self.history_list = QListWidget()
        self.history_list.setObjectName("tanyaDoraHistoryList")
        self.history_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.history_list.customContextMenuRequested.connect(
            lambda position: self._history_context_menu(position)
        )
        self.history_list.currentItemChanged.connect(
            lambda current, previous: self._on_history_selected(current, previous)
        )
        history_layout.addWidget(self.history_list, 1)

        history_actions = QHBoxLayout()
        self.rename_button = QPushButton("Ganti judul")
        self.rename_button.setObjectName("tanyaDoraSmallButton")
        self.rename_button.clicked.connect(
            lambda _checked=False: self._rename_conversation()
        )
        history_actions.addWidget(self.rename_button)
        self.delete_button = QPushButton("Hapus")
        self.delete_button.setObjectName("tanyaDoraSmallButton")
        self.delete_button.clicked.connect(
            lambda _checked=False: self._delete_conversation()
        )
        history_actions.addWidget(self.delete_button)
        history_layout.addLayout(history_actions)
        privacy_note = QLabel("Riwayat tersimpan lokal di SQLite.")
        privacy_note.setObjectName("tanyaDoraPrivacyNote")
        privacy_note.setWordWrap(True)
        history_layout.addWidget(privacy_note)
        workspace.addWidget(history_panel)

        chat_panel = QFrame()
        chat_panel.setObjectName("tanyaDoraChatPanel")
        chat_layout = QVBoxLayout(chat_panel)
        chat_layout.setContentsMargins(ui_px(18), ui_px(16), ui_px(18), ui_px(16))
        chat_layout.setSpacing(ui_px(10))

        chat_actions = QHBoxLayout()
        chat_actions.addStretch(1)
        self.copy_button = QPushButton("Salin jawaban")
        self.copy_button.setObjectName("tanyaDoraSmallButton")
        self.copy_button.clicked.connect(
            lambda _checked=False: self._copy_last_answer()
        )
        chat_actions.addWidget(self.copy_button)
        self.regenerate_button = QPushButton("Buat ulang")
        self.regenerate_button.setObjectName("tanyaDoraSmallButton")
        self.regenerate_button.clicked.connect(
            lambda _checked=False: self._regenerate()
        )
        chat_actions.addWidget(self.regenerate_button)
        chat_layout.addLayout(chat_actions)

        self.transcript = QTextEdit()
        self.transcript.setObjectName("tanyaDoraTranscript")
        self.transcript.setReadOnly(True)
        self.transcript.setAcceptRichText(False)
        self.transcript.setPlaceholderText(
            "Mulai percakapan. Tanpa Ollama, coba: halo, apa itu DORA, atau apa itu data sains."
        )
        chat_layout.addWidget(self.transcript, 1)

        references_frame = QFrame()
        references_frame.setObjectName("tanyaDoraReferences")
        self.references_frame = references_frame
        references_frame.setMinimumHeight(ui_px(116))
        references_layout = QHBoxLayout(references_frame)
        references_layout.setContentsMargins(ui_px(12), ui_px(9), ui_px(12), ui_px(9))
        references_layout.setSpacing(ui_px(12))
        references_title = QLabel("Sumber & hasil tool")
        references_title.setObjectName("tanyaDoraReferenceHeading")
        references_title.setAlignment(Qt.AlignTop)
        references_layout.addWidget(references_title)
        self.source_list = QListWidget()
        self.source_list.setObjectName("tanyaDoraSourceList")
        self.source_list.setMaximumHeight(ui_px(90))
        self.source_list.currentItemChanged.connect(
            lambda current, previous: self._on_source_selected(current, previous)
        )
        references_layout.addWidget(self.source_list, 1)
        self.source_detail = QLabel("Sumber yang dipakai akan muncul di sini.")
        self.source_detail.setObjectName("tanyaDoraSourceDetail")
        self.source_detail.setWordWrap(True)
        self.source_detail.setMinimumWidth(ui_px(170))
        self.source_detail.setMaximumWidth(ui_px(260))
        references_layout.addWidget(self.source_detail)
        chat_layout.addWidget(references_frame)

        self.activity_label = QLabel(
            "Tanpa Ollama, Tanya DORA memakai balasan contoh lokal untuk pengujian."
        )
        self.activity_label.setObjectName("tanyaDoraActivity")
        self.activity_label.setWordWrap(True)
        chat_layout.addWidget(self.activity_label)

        quick_actions = QHBoxLayout()
        quick_actions.setContentsMargins(0, 0, 0, 0)
        quick_actions.setSpacing(ui_px(6))
        self.summarize_button = QPushButton("Rangkum dataset")
        self.summarize_button.setObjectName("tanyaDoraQuickAction")
        self.summarize_button.setCursor(Qt.PointingHandCursor)
        self.summarize_button.setToolTip(
            "Buat ringkasan dataset aktif: ukuran, kualitas data, kolom penting, temuan, dan saran langkah berikutnya."
        )
        self.summarize_button.setAccessibleName("Rangkum dataset aktif")
        self.summarize_button.clicked.connect(
            lambda _checked=False: self._summarize_dataset()
        )
        quick_actions.addWidget(self.summarize_button)
        quick_actions.addStretch(1)
        chat_layout.addLayout(quick_actions)

        input_row = QHBoxLayout()
        input_row.setSpacing(ui_px(10))
        self.message_input = QPlainTextEdit()
        self.message_input.setObjectName("tanyaDoraInput")
        self.message_input.setToolTip(
            "Enter untuk mengirim pesan. Shift+Enter untuk membuat baris baru."
        )
        self.message_input.setAccessibleDescription(
            "Tekan Enter untuk mengirim pesan atau Shift+Enter untuk membuat baris baru."
        )
        self.message_input.setPlaceholderText(
            "Tanpa Ollama, coba: halo, apa itu DORA, atau apa itu data sains…"
        )
        self.message_input.setFixedHeight(ui_px(88))
        self.message_input.installEventFilter(self)
        self.message_input.viewport().installEventFilter(self)
        self.message_input.setTabChangesFocus(True)
        input_row.addWidget(self.message_input, 1)
        send_buttons = QVBoxLayout()
        send_buttons.setSpacing(ui_px(7))
        self.send_button = QPushButton("Kirim")
        self.send_button.setObjectName("primaryButton")
        self.send_button.setMinimumWidth(ui_px(94))
        self.send_button.clicked.connect(
            lambda _checked=False: self._send_message()
        )
        send_buttons.addWidget(self.send_button)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("tanyaDoraStopButton")
        self.stop_button.setMinimumWidth(ui_px(94))
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(
            lambda _checked=False: self._stop_generation()
        )
        send_buttons.addWidget(self.stop_button)
        send_buttons.addStretch(1)
        input_row.addLayout(send_buttons)
        chat_layout.addLayout(input_row)
        workspace.addWidget(chat_panel)
        workspace.setStretchFactor(0, 0)
        workspace.setStretchFactor(1, 1)
        workspace.setSizes([ui_px(230), ui_px(900)])
        self.workspace = workspace
        self.chat_panel = chat_panel
        if self.compact_mode:
            history_panel.hide()
            self.copy_button.hide()
            self.regenerate_button.hide()
            references_frame.hide()
            self.activity_label.hide()
            self.transcript.hide()

            self.compact_messages_scroll = QScrollArea()
            self.compact_messages_scroll.setObjectName("tanyaDoraMessagesScroll")
            self.compact_messages_scroll.setWidgetResizable(True)
            self.compact_messages_scroll.setFrameShape(QFrame.NoFrame)
            self.message_list_host = QWidget()
            self.message_list_host.setObjectName("tanyaDoraMessageList")
            self.message_list_layout = QVBoxLayout(self.message_list_host)
            self.message_list_layout.setContentsMargins(ui_px(4), ui_px(8), ui_px(4), ui_px(8))
            self.message_list_layout.setSpacing(ui_px(8))
            self.compact_messages_scroll.setWidget(self.message_list_host)
            chat_layout.removeWidget(self.transcript)
            chat_layout.insertWidget(1, self.compact_messages_scroll, 1)

            self.message_input.setFixedHeight(ui_px(48))
            self.message_input.setPlaceholderText("Tulis pesan... (Enter untuk kirim)")
            self.send_button.setText("→")
            self.send_button.setAccessibleName("Kirim pesan")
            self.send_button.setToolTip("Kirim pesan")
            self.send_button.setMinimumWidth(ui_px(44))
            self.send_button.setFixedSize(ui_px(44), ui_px(44))
            self.stop_button.hide()
            chat_layout.setContentsMargins(ui_px(10), ui_px(8), ui_px(10), ui_px(10))
            chat_layout.setSpacing(ui_px(7))
            root.setStretch(1, 1)
            self._render_messages(())

        self._input_min_height = ui_px(48) if self.compact_mode else ui_px(88)
        self._input_max_height = ui_px(140) if self.compact_mode else ui_px(210)
        # Connect through a plain function holding a weak reference instead of
        # the bound method. A bound-method connection makes PySide resolve the
        # slot on this page's meta-object; while the page is being destroyed
        # that lookup sees a bare QWidget and logs "addMetaMethod: Cannot add
        # dynamic method ... No Wrapper found".
        page_ref = weakref.ref(self)

        def fit_input_height_on_change() -> None:
            page = page_ref()
            if page is None or page._is_shutting_down or not shiboken6.isValid(page):
                return
            page._fit_input_height()

        self._fit_input_height_hook = fit_input_height_on_change
        self.message_input.textChanged.connect(fit_input_height_on_change)
        self._fit_input_height()
        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self.message_input)
        shortcut.activated.connect(lambda: self._send_message())
        shortcut_alt = QShortcut(QKeySequence("Ctrl+Enter"), self.message_input)
        shortcut_alt.activated.connect(lambda: self._send_message())

    def _initialize_local_test_mode(self) -> None:
        """Prepare offline chat without starting a background Ollama request."""
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem("Balasan uji lokal (tanpa Ollama)", None)
        self.model_combo.setEnabled(False)
        self.model_combo.blockSignals(False)
        self.refresh_button.setEnabled(True)
        self.send_button.setEnabled(True)
        self._set_model_status(
            "Mode uji lokal siap · klik Perbarui model untuk memeriksa Ollama",
            "warning",
        )

    @Slot(bool)
    def _toggle_settings_panel(self, expanded: bool) -> None:
        self.settings_panel.setVisible(bool(expanded))
        self.settings_toggle_button.setText(
            "Tutup pengaturan" if expanded else "Pengaturan chat"
        )

    @Slot(bool)
    def _on_dkb_setting_changed(self, enabled: bool) -> None:
        self.embedding_combo.setEnabled(bool(enabled))

    @Slot()
    def _save_chat_settings(self) -> None:
        self._settings.setValue("tanya_dora/model", str(self.model_combo.currentData() or ""))
        self._settings.setValue("tanya_dora/temperature", self.temperature_spin.value())
        self._settings.setValue("tanya_dora/include_dkb", self.include_dkb_checkbox.isChecked())
        self._settings.setValue(
            "tanya_dora/embedding_model", str(self.embedding_combo.currentData() or "")
        )
        self._settings.setValue(
            "tanya_dora/instructions", self.instructions_edit.toPlainText().strip()[:4000]
        )
        self._settings.sync()
        if hasattr(self, "activity_label"):
            self.activity_label.setText("Pengaturan chat lokal tersimpan.")

    # ── Drag to reposition compact overlay ───────────────────────────────
    def _header_contains(self, pos: "QPoint") -> bool:
        """Return True if pos (widget-local) is within the header area."""
        sep = self.findChild(QFrame, "tanyaDoraHeaderSep")
        if sep is not None:
            return pos.y() <= sep.geometry().bottom()
        return pos.y() <= 60

    def mousePressEvent(self, event) -> None:
        if (
            self.compact_mode
            and event.button() == Qt.LeftButton
            and self._header_contains(event.position().toPoint())
        ):
            self._drag_pos = event.globalPosition().toPoint() - self.parentWidget().frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.compact_mode and self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            parent = self.parentWidget()
            if parent is not None:
                new_top_left = event.globalPosition().toPoint() - self._drag_pos
                # Clamp so widget stays within parent bounds
                pw, ph = parent.width(), parent.height()
                sw, sh = self.width(), self.height()
                x = max(0, min(new_top_left.x(), pw - sw))
                y = max(0, min(new_top_left.y(), ph - sh))
                self.move(x, y)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_pos = None
        super().mouseReleaseEvent(event)

    @Slot()
    def _fit_input_height(self) -> None:
        """Grow the message box with its text (wrapped lines included), up to a cap."""
        edit = self.message_input
        document = edit.document()
        lines = max(1, int(round(document.documentLayout().documentSize().height())))
        chrome = edit.height() - edit.viewport().height()
        wanted = (
            lines * edit.fontMetrics().lineSpacing()
            + int(document.documentMargin() * 2)
            + max(chrome, 0)
        )
        wanted = max(self._input_min_height, min(self._input_max_height, wanted))
        if edit.height() != wanted:
            edit.setFixedHeight(wanted)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.message_input and event.type() == QEvent.Type.Resize:
            self._fit_input_height()
        if (
            watched in (self.message_input, self.message_input.viewport())
            and event.type() == QEvent.Type.KeyPress
        ):
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                if event.modifiers() & Qt.ShiftModifier:
                    # Shift+Enter: insert newline
                    return False
                self._send_message()
                return True
        return super().eventFilter(watched, event)

    @Slot()
    def _refresh_models(self) -> None:
        if self._is_shutting_down:
            return
        if self._model_thread is not None and self._model_thread.isRunning():
            return
        self.refresh_button.setEnabled(False)
        self.model_status.setText("Memeriksa Ollama dan model lokal…")
        self.model_status.setProperty("state", "pending")
        self._polish_status()
        thread = _ModelRefreshThread(self.llm_manager, self)
        thread.completed.connect(
            lambda models, status: self._queue_ui_callback(
                self._on_models_refreshed, models, status
            )
        )
        thread.finished.connect(
            lambda thread=thread: self._queue_ui_callback(
                self._model_refresh_finished, thread
            )
        )
        self._model_thread = thread
        thread.start()

    @Slot(object, object)
    def _on_models_refreshed(self, models: object, status: object) -> None:
        model_items = tuple(item for item in models if isinstance(item, LocalModel))
        self._current_models = model_items
        previous_chat = self.model_combo.currentData()
        active_runtime = self.model_version_store.get_active_runtime_model()
        active_model_name = str(active_runtime.get("model_name") or "") if active_runtime else ""
        previous_embedding = self.embedding_combo.currentData() or self._settings.value(
            "tanya_dora/embedding_model", ""
        )
        self.model_combo.blockSignals(True)
        self.embedding_combo.blockSignals(True)
        self.model_combo.clear()
        self.embedding_combo.clear()
        self.embedding_combo.addItem("Keyword saja", None)
        if not model_items:
            self.model_combo.addItem("Tidak ada model lokal", None)
            self.model_combo.setEnabled(False)
        else:
            self.model_combo.setEnabled(True)
            self.model_combo.addItem("Pilih model lokal", None)
        for model in model_items:
            display = f"{model.name} · {model.size_label}"
            self.model_combo.addItem(display, model.name)
            self.model_combo.setItemData(self.model_combo.count() - 1, model.name, Qt.ToolTipRole)
            self.embedding_combo.addItem(model.name, model.name)
        chat_index = self.model_combo.findData(previous_chat) if previous_chat else -1
        if chat_index < 0 and active_model_name:
            chat_index = self.model_combo.findData(active_model_name)
        if chat_index < 0:
            saved_model_name = str(self._settings.value("tanya_dora/model", "") or "")
            chat_index = self.model_combo.findData(saved_model_name)
        if chat_index < 0 and model_items:
            chat_index = 0
        if chat_index >= 0:
            self.model_combo.setCurrentIndex(chat_index)
        embedding_index = self.embedding_combo.findData(previous_embedding)
        if embedding_index < 0:
            embedding_index = 0
        self.embedding_combo.setCurrentIndex(embedding_index)
        self.model_combo.blockSignals(False)
        self.embedding_combo.blockSignals(False)
        self.refresh_button.setEnabled(True)
        self._on_model_changed(self.model_combo.currentIndex())

        ollama_status = status if isinstance(status, OllamaStatus) else None
        if ollama_status is None or not ollama_status.available:
            detail = ollama_status.detail if ollama_status else "Status Ollama tidak tersedia."
            self._set_model_status("Mode uji lokal aktif · Ollama tidak tersedia", "warning")
            self.model_status.setToolTip(
                f"{detail} Balasan contoh tersedia tanpa Ollama; balasan bukan hasil model AI."
            )
            self.send_button.setEnabled(not self._is_generating())
        elif not model_items:
            self._set_model_status(
                "Mode uji lokal aktif · belum ada model Ollama terpasang", "warning"
            )
            self.send_button.setEnabled(not self._is_generating())
        else:
            if self.model_combo.currentData():
                self._set_model_status(
                    f"Ollama lokal aktif · {len(model_items)} model terpasang", "ready"
                )
                self.send_button.setEnabled(not self._is_generating())
            else:
                active_detail = (
                    f"Model aktif tersimpan {active_model_name} tidak tersedia; pilih model baru secara eksplisit"
                    if active_model_name else "Pilih model lokal sebelum chat"
                )
                self._set_model_status(
                    f"Ollama aktif · {len(model_items)} model · {active_detail} · mode uji juga tersedia",
                    "warning",
                )
                self.send_button.setEnabled(not self._is_generating())
        self._update_action_buttons()

    def set_active_model(self, model_name: str) -> bool:
        """Apply an explicitly selected local model to the open chat page."""
        normalized = str(model_name or "").strip()
        index = self.model_combo.findData(normalized)
        if index < 0:
            self._refresh_models()
            return False
        self.model_combo.setCurrentIndex(index)
        return str(self.model_combo.currentData() or "") == normalized

    def _model_refresh_finished(self, thread: _ModelRefreshThread) -> None:
        if self._model_thread is thread:
            self._model_thread = None
        thread.deleteLater()

    def _queue_ui_callback(self, callback, *args) -> None:
        """Run worker notifications on this page's Qt thread, while it is alive."""
        if self._is_shutting_down:
            return
        QTimer.singleShot(
            0,
            self,
            lambda callback=callback, args=args: self._run_ui_callback(callback, args),
        )

    def _persist_temporary_conversation_ids(self) -> None:
        if self._temporary_conversation_ids:
            self._settings.setValue(
                self.TEMPORARY_CONVERSATIONS_SETTING,
                sorted(self._temporary_conversation_ids),
            )
        else:
            self._settings.remove(self.TEMPORARY_CONVERSATIONS_SETTING)
        self._settings.sync()

    def _mark_temporary_conversation(self, conversation_id: str) -> None:
        normalized_id = str(conversation_id or "").strip()
        if not normalized_id:
            return
        self._temporary_conversation_ids.add(normalized_id)
        self._persist_temporary_conversation_ids()

    def _remove_stale_temporary_conversations(self) -> None:
        stale_ids = self._settings.value(
            self.TEMPORARY_CONVERSATIONS_SETTING,
            [],
            type=list,
        )
        if isinstance(stale_ids, str):
            stale_ids = [stale_ids]
        failed_ids = []
        for conversation_id in stale_ids:
            normalized_id = str(conversation_id or "").strip()
            if not normalized_id:
                continue
            try:
                self.conversation_store.delete_conversation(normalized_id)
            except Exception:
                failed_ids.append(normalized_id)
        if failed_ids:
            self._settings.setValue(self.TEMPORARY_CONVERSATIONS_SETTING, failed_ids)
        else:
            self._settings.remove(self.TEMPORARY_CONVERSATIONS_SETTING)
        self._settings.sync()

    def _run_ui_callback(self, callback, args) -> None:
        if self._is_shutting_down:
            return
        try:
            callback(*args)
        except Exception as error:
            detail = str(error).strip() or error.__class__.__name__
            self.activity_label.setText(f"Pembaruan Tanya DORA gagal: {detail[:240]}")
            self._finish_generation_state()

    @Slot(int)
    def _on_model_changed(self, _index: int) -> None:
        model_name = self.model_combo.currentData()
        if model_name:
            self._settings.setValue("tanya_dora/model", str(model_name))
            try:
                model = self.llm_manager.select_cached_model(str(model_name))
            except Exception:
                self._set_model_status("Model belum masuk inventaris terbaru.", "warning")
            else:
                self._set_model_status(
                    f"Model dipilih · {model.name} · {model.size_label}", "ready"
                )
                self.send_button.setEnabled(not self._is_generating())
        else:
            active_runtime = self.model_version_store.get_active_runtime_model()
            if active_runtime:
                self._set_model_status(
                    f"Model aktif {active_runtime.get('model_name')} tidak tersedia; balasan contoh mode uji siap dipakai.",
                    "warning",
                )
            else:
                self._set_model_status("Mode uji lokal siap · pilih model Ollama untuk jawaban AI", "warning")
            self.send_button.setEnabled(not self._is_generating())

    def _set_model_status(self, text: str, state: str) -> None:
        self.model_status.setText(text)
        self.model_status.setToolTip(text)
        self.model_status.setProperty("state", state)
        self._polish_status()

    def _polish_status(self) -> None:
        self.model_status.style().unpolish(self.model_status)
        self.model_status.style().polish(self.model_status)

    def _load_conversations(self, select_id: str | None = None) -> None:
        conversations = self.conversation_store.list_conversations()
        self.history_list.blockSignals(True)
        self.history_list.clear()
        target = select_id or self._active_conversation_id
        for conversation in conversations:
            item = QListWidgetItem(conversation.title)
            item.setData(Qt.UserRole, conversation.conversation_id)
            item.setToolTip(conversation.title)
            self.history_list.addItem(item)
            if conversation.conversation_id == target:
                self.history_list.setCurrentItem(item)
        if self.history_list.currentItem() is None and conversations:
            self.history_list.setCurrentRow(0)
        self.history_list.blockSignals(False)
        selected = self.history_list.currentItem()
        if selected is not None:
            self._activate_conversation(str(selected.data(Qt.UserRole)))
        else:
            self._active_conversation_id = None
            self._render_messages(())
        self._update_action_buttons()

    def _load_conversations_sidebar_only(self, select_id: str | None = None) -> None:
        """Refresh the history sidebar without re-rendering the chat area.

        Use this after a local-mode send where the chat area has already been
        rendered, to avoid an extra _render_compact_messages call that would
        trigger another widget create/destroy cycle while the MainWindow scale
        timer (_refresh_new_widget_scale) may still hold references to the
        previous round of chat bubble widgets.
        """
        conversations = self.conversation_store.list_conversations()
        target = select_id or self._active_conversation_id
        self.history_list.blockSignals(True)
        self.history_list.clear()
        for conversation in conversations:
            item = QListWidgetItem(conversation.title)
            item.setData(Qt.UserRole, conversation.conversation_id)
            item.setToolTip(conversation.title)
            self.history_list.addItem(item)
            if conversation.conversation_id == target:
                self.history_list.setCurrentItem(item)
        if self.history_list.currentItem() is None and conversations:
            self.history_list.setCurrentRow(0)
        self.history_list.blockSignals(False)
        # Keep _active_conversation_id in sync without calling _activate_conversation
        # (which would re-render the chat area).
        selected = self.history_list.currentItem()
        if selected is not None:
            self._active_conversation_id = str(selected.data(Qt.UserRole))
        self._update_action_buttons()

    def _activate_conversation(self, conversation_id: str) -> None:
        self._active_conversation_id = conversation_id
        self._last_response = None
        messages = self.conversation_store.get_messages(conversation_id)
        self._render_messages(messages)
        last_assistant = next((message for message in reversed(messages) if message.role == "assistant"), None)
        self._show_sources(last_assistant.sources if last_assistant else ())
        self._update_action_buttons()

    def _render_messages(
        self,
        messages: Sequence[ConversationMessage],
        *,
        streaming_text: str = "",
    ) -> None:
        if self.compact_mode:
            self._render_compact_messages(messages, streaming_text=streaming_text)
            return
        self.transcript.clear()
        if not messages:
            self.transcript.setPlainText(
                "Selamat datang di Tanya DORA.\n\n"
                "Tanpa Ollama, kamu tetap bisa mencoba balasan contoh lokal: halo, apa itu DORA, "
                "data sains, dataset, analisis data, machine learning, dan AI. Balasan uji "
                "bukan hasil model AI. Pilih model Ollama untuk jawaban AI yang lebih bebas.\n\n"
                "Dokumen percakapan disimpan di database lokal yang terpisah dari Knowledge Base."
            )
            return
        for index, message in enumerate(messages):
            if index:
                self.transcript.append("")
            if message.role != "user" and message.model == "mode-uji-lokal":
                label = "Tanya DORA · balasan uji"
            elif message.role == "user":
                label = "Anda"
            elif message.status == "interrupted":
                label = "Tanya DORA · dihentikan"
            elif message.status == "error":
                label = "Tanya DORA · perlu diperiksa"
            else:
                label = "Tanya DORA"
            self.transcript.append(f"{label}\n{message.content}")
        cursor = self.transcript.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()

    def _render_compact_messages(
        self,
        messages: Sequence[ConversationMessage],
        *,
        streaming_text: str = "",
    ) -> None:
        if self.message_list_layout is None or self.message_list_host is None:
            return
        # Use setParent(None) instead of deleteLater() so each widget's C++ object
        # is destroyed immediately and synchronously.  deleteLater() defers destruction
        # to the next event-loop iteration; during that window the MainWindow
        # _refresh_new_widget_scale timer can try to access the C++ object via
        # _apply_widget_scale / findChildren, causing an access violation.
        while self.message_list_layout.count():
            item = self.message_list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)  # immediate C++ destruction, no deferred deletion

        entries = [(message.role, message.content, message) for message in messages]
        if not entries:
            entries = [
                (
                    "assistant",
                    "Halo! Aku Tanya DORA. Tanyakan apa saja, misalnya tentang DORA atau data sains.",
                    None,
                )
            ]
        if streaming_text:
            entries.append(("assistant", streaming_text, None))

        available_width = self.compact_messages_scroll.viewport().width()
        if available_width > 0:
            self.message_list_host.setMinimumWidth(available_width)
        bubble_width = min(
            ui_px(330),
            max(ui_px(170), (available_width or ui_px(380)) - ui_px(38)),
        )
        for role, content, message in entries:
            row = QWidget(self.message_list_host)
            row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(0)
            user_message = role == "user"
            if user_message:
                row_layout.addStretch(1)

            bubble = QFrame(row)
            bubble.setObjectName(
                "tanyaDoraUserBubble" if user_message else "tanyaDoraAssistantBubble"
            )
            bubble_layout = QVBoxLayout(bubble)
            bubble_layout.setContentsMargins(ui_px(12), ui_px(9), ui_px(12), ui_px(9))
            bubble_layout.setSpacing(ui_px(3))

            if message is not None and not user_message:
                if message.model == "mode-uji-lokal":
                    tag_text = "BALASAN UJI"
                elif message.model == LOCAL_SUMMARY_MODEL:
                    tag_text = "RINGKASAN LOKAL"
                elif message.status == "interrupted":
                    tag_text = "DIHENTIKAN"
                elif message.status == "error":
                    tag_text = "PERLU DIPERIKSA"
                else:
                    tag_text = ""
                if tag_text:
                    tag = QLabel(tag_text)
                    tag.setObjectName("tanyaDoraDemoTag")
                    bubble_layout.addWidget(tag)

            text_label = QLabel(str(content))
            text_label.setObjectName("tanyaDoraBubbleText")
            text_label.setWordWrap(True)
            text_label.setTextInteractionFlags(Qt.NoTextInteraction)
            text_width = min(
                bubble_width - ui_px(24),
                max(ui_px(48), text_label.fontMetrics().horizontalAdvance(str(content)[:34])),
            )
            bubble.setFixedWidth(text_width + ui_px(24))
            text_label.setMinimumWidth(text_width)
            text_label.setMaximumWidth(text_width)
            bubble_layout.addWidget(text_label)
            row_layout.addWidget(bubble)
            if not user_message:
                row_layout.addStretch(1)
            self.message_list_layout.addWidget(row)

        self.message_list_layout.addStretch(1)
        QTimer.singleShot(0, self, self._scroll_compact_messages_to_bottom)

    def _scroll_compact_messages_to_bottom(self) -> None:
        if self.compact_mode and self.compact_messages_scroll is not None:
            scrollbar = self.compact_messages_scroll.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    # ------------------------------------------------------------------
    # Typing indicator (local-mode delay animation)
    # ------------------------------------------------------------------

    def _start_typing_indicator(self) -> None:
        """Add an animated 'mengetik…' bubble and start the dot-pulse timer."""
        if self.message_list_layout is None or self.message_list_host is None:
            return
        self._stop_typing_indicator()          # clear any stale indicator
        self._typing_dot_frame = 0

        # Build the typing bubble row
        row = QWidget(self.message_list_host)
        row.setObjectName("tanyaDoraTypingRow")
        row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)

        bubble = QFrame(row)
        bubble.setObjectName("tanyaDoraTypingBubble")
        bubble_layout = QHBoxLayout(bubble)
        bubble_layout.setContentsMargins(ui_px(14), ui_px(10), ui_px(14), ui_px(10))
        bubble_layout.setSpacing(ui_px(5))

        # Three dot labels
        self._typing_dots: list[QLabel] = []
        for _ in range(3):
            dot = QLabel("●")
            dot.setObjectName("tanyaDoraTypingDot")
            bubble_layout.addWidget(dot)
            self._typing_dots.append(dot)

        row_layout.addWidget(bubble)
        row_layout.addStretch(1)

        # Remove trailing stretch, add row, re-add stretch
        last = self.message_list_layout.count() - 1
        if last >= 0:
            stretch_item = self.message_list_layout.takeAt(last)
            del stretch_item
        self.message_list_layout.addWidget(row)
        self.message_list_layout.addStretch(1)
        self._typing_bubble = row
        QTimer.singleShot(0, self, self._scroll_compact_messages_to_bottom)

        # Animate dots: each dot lights up in turn at 350 ms intervals
        self._typing_dot_timer = QTimer(self)
        self._typing_dot_timer.setInterval(350)
        self._typing_dot_timer.timeout.connect(self._tick_typing_dots)
        self._typing_dot_timer.start()

    def _tick_typing_dots(self) -> None:
        """Cycle the lit dot through the three dots."""
        if not hasattr(self, "_typing_dots") or not self._typing_dots:
            return
        n = len(self._typing_dots)
        self._typing_dot_frame = (self._typing_dot_frame + 1) % n
        for i, dot in enumerate(self._typing_dots):
            dot.setProperty("active", i == self._typing_dot_frame)
            dot.style().unpolish(dot)
            dot.style().polish(dot)

    def _stop_typing_indicator(self) -> None:
        """Remove the typing bubble and stop the dot timer."""
        if self._typing_dot_timer is not None:
            self._typing_dot_timer.stop()
            self._typing_dot_timer.deleteLater()
            self._typing_dot_timer = None
        if self._typing_bubble is not None:
            # Remove from layout then destroy immediately (avoid deleteLater race)
            if self.message_list_layout is not None:
                idx = self.message_list_layout.indexOf(self._typing_bubble)
                if idx >= 0:
                    item = self.message_list_layout.takeAt(idx)
                    del item
            self._typing_bubble.setParent(None)
            self._typing_bubble = None
        self._typing_dots = []

    @Slot()
    def _deliver_local_answer(self) -> None:
        """Called after the typing delay: save the answer and render it."""
        if self._typing_timer is not None:
            self._typing_timer.deleteLater()
            self._typing_timer = None
        self._stop_typing_indicator()

        answer = self._pending_local_answer or ""
        conversation_id = self._pending_conversation_id
        self._pending_local_answer = None
        self._pending_conversation_id = None

        if not conversation_id or self._is_shutting_down:
            self.send_button.setEnabled(True)
            self._update_action_buttons()
            return

        self.conversation_store.append_message(
            conversation_id,
            "assistant",
            answer,
            model="mode-uji-lokal",
        )
        final_messages = self.conversation_store.get_messages(conversation_id)
        self._render_messages(final_messages)
        self._load_conversations_sidebar_only(conversation_id)
        self.activity_label.setText(
            "Balasan contoh untuk pengujian · tanpa Ollama, tanpa training, dan tanpa pencarian online."
        )
        self.send_button.setEnabled(True)
        self._update_action_buttons()

    @Slot()
    def _show_compact_menu(self) -> None:
        menu = QMenu(self)
        settings_text = "Sembunyikan pengaturan" if self.settings_panel.isVisible() else "Pengaturan chat"
        settings_action = menu.addAction(settings_text)
        settings_action.triggered.connect(
            lambda: self.settings_panel.setVisible(not self.settings_panel.isVisible())
        )
        history_menu = menu.addMenu("Riwayat percakapan")
        if self.history_list.count() == 0:
            empty_action = history_menu.addAction("Belum ada percakapan")
            empty_action.setEnabled(False)
        else:
            for index in range(self.history_list.count()):
                item = self.history_list.item(index)
                conversation_id = str(item.data(Qt.UserRole))
                action = history_menu.addAction(item.text())
                action.setCheckable(True)
                action.setChecked(conversation_id == self._active_conversation_id)
                action.triggered.connect(
                    lambda _checked=False, target_id=conversation_id: self._select_compact_conversation(target_id)
                )
        menu.addSeparator()
        copy_action = menu.addAction("Salin jawaban terakhir")
        copy_action.setEnabled(self.copy_button.isEnabled())
        copy_action.triggered.connect(
            lambda _checked=False: self._copy_last_answer()
        )
        regenerate_action = menu.addAction("Buat ulang jawaban")
        regenerate_action.setEnabled(self.regenerate_button.isEnabled())
        regenerate_action.triggered.connect(
            lambda _checked=False: self._regenerate()
        )
        menu.exec(self.settings_toggle_button.mapToGlobal(self.settings_toggle_button.rect().bottomLeft()))

    def _select_compact_conversation(self, conversation_id: str) -> None:
        for index in range(self.history_list.count()):
            item = self.history_list.item(index)
            if str(item.data(Qt.UserRole)) == conversation_id:
                self.history_list.setCurrentItem(item)
                return
        self._activate_conversation(conversation_id)

    @Slot()
    def _close_compact_overlay(self) -> None:
        self.hide()
        main_window = self.window()
        current_key = getattr(main_window, "_current_page_key", "dashboard")
        if hasattr(main_window, "set_active_button"):
            main_window.set_active_button(current_key or "dashboard")

    def _position_compact_overlay(self) -> None:
        if not self.compact_mode:
            return
        parent = self.parentWidget()
        if parent is None or parent.width() <= 0 or parent.height() <= 0:
            return
        margin = ui_px(18)
        width = min(ui_px(420), max(ui_px(300), parent.width() - margin * 2))
        height = min(ui_px(640), max(ui_px(360), parent.height() - margin * 2))
        width = min(width, parent.width() - margin * 2)
        height = min(height, parent.height() - margin * 2)
        self.setGeometry(
            parent.width() - width - margin,
            parent.height() - height - margin,
            width,
            height,
        )
        if getattr(self, "_compact_shadow", None) is None:
            shadow = QGraphicsDropShadowEffect(self)
            shadow.setBlurRadius(ui_px(24))
            shadow.setOffset(0, ui_px(6))
            shadow.setColor(QColor(23, 56, 86, 48))
            self.setGraphicsEffect(shadow)
            self._compact_shadow = shadow
        if self.isVisible():
            self.raise_()

    @Slot(QListWidgetItem, QListWidgetItem)
    def _on_history_selected(self, current: QListWidgetItem | None, _previous) -> None:
        if current is not None:
            self._activate_conversation(str(current.data(Qt.UserRole)))

    @Slot()
    def _new_conversation(self) -> None:
        if self._is_generating():
            return
        conversation = self.conversation_store.create_conversation()
        self._mark_temporary_conversation(conversation.conversation_id)
        self._active_conversation_id = conversation.conversation_id
        self._load_conversations(conversation.conversation_id)
        self.message_input.setFocus()

    @Slot()
    def _rename_conversation(self) -> None:
        conversation = self._selected_conversation()
        if conversation is None:
            return
        title, accepted = QInputDialog.getText(
            self,
            "Ganti judul percakapan",
            "Judul:",
            text=conversation.title,
        )
        if not accepted:
            return
        try:
            self.conversation_store.rename_conversation(conversation.conversation_id, title)
        except (ValueError, ConversationStoreError) as error:
            QMessageBox.warning(self, "Judul tidak dapat disimpan", str(error))
            return
        self._load_conversations(conversation.conversation_id)

    @Slot()
    def _delete_conversation(self) -> None:
        conversation = self._selected_conversation()
        if conversation is None:
            return
        answer = QMessageBox.question(
            self,
            "Hapus percakapan",
            f"Hapus '{conversation.title}' dan seluruh pesannya dari penyimpanan lokal?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.conversation_store.delete_conversation(conversation.conversation_id)
        self._temporary_conversation_ids.discard(conversation.conversation_id)
        self._persist_temporary_conversation_ids()
        self._active_conversation_id = None
        self._load_conversations()

    @Slot(QPoint)
    def _history_context_menu(self, position) -> None:
        item = self.history_list.itemAt(position)
        if item is None:
            return
        self.history_list.setCurrentItem(item)
        from PySide6.QtWidgets import QMenu

        menu = QMenu(self)
        rename_action = menu.addAction("Ganti judul")
        delete_action = menu.addAction("Hapus percakapan")
        chosen = menu.exec(self.history_list.mapToGlobal(position))
        if chosen is rename_action:
            self._rename_conversation()
        elif chosen is delete_action:
            self._delete_conversation()

    def _selected_conversation(self):
        item = self.history_list.currentItem()
        if item is None:
            return None
        return self.conversation_store.get_conversation(str(item.data(Qt.UserRole)))

    @Slot()
    @Slot()
    def _summarize_dataset(self) -> None:
        """Quick action: summarise the active dataset.

        With a local model the request goes through the normal agent chat,
        which calls the summarize_dataset tool. Without one, DORA computes the
        same deterministic summary itself and posts it as plain text.
        """
        if self._is_generating():
            return
        if str(self.model_combo.currentData() or "").strip():
            self._next_turn_instructions = SUMMARY_AGENT_INSTRUCTION
            self.message_input.setPlainText(SUMMARY_REQUEST_TEXT)
            self._send_message()
            return
        try:
            context = (
                self.tool_context_provider()
                if callable(self.tool_context_provider)
                else None
            )
        except Exception as error:
            self.activity_label.setText(f"Konteks dataset tidak dapat dibaca: {error}")
            return
        context = context if isinstance(context, Mapping) else {}
        dataframe = context.get("dataframe")
        dataset_info = context.get("active_dataset")
        name = dataset_info.get("name") if isinstance(dataset_info, Mapping) else None

        conversation_id = self._active_conversation_id
        if conversation_id is None:
            conversation = self.conversation_store.create_conversation()
            conversation_id = conversation.conversation_id
            self._active_conversation_id = conversation_id
        self._mark_temporary_conversation(conversation_id)
        self.conversation_store.append_message(conversation_id, "user", SUMMARY_REQUEST_TEXT)
        self._load_conversations(conversation_id)
        if dataframe is None:
            self._post_local_summary(conversation_id, NO_DATASET_ANSWER)
            return

        self.activity_label.setText("Menghitung ringkasan dataset secara lokal…")
        self.send_button.setEnabled(False)
        self._start_typing_indicator()
        thread = _DatasetSummaryThread(dataframe, name, parent=self)
        thread.completed.connect(
            lambda text, cid=conversation_id: self._queue_ui_callback(
                self._on_local_summary_ready, cid, text
            )
        )
        thread.failed.connect(
            lambda detail, cid=conversation_id: self._queue_ui_callback(
                self._on_local_summary_ready,
                cid,
                f"Ringkasan dataset gagal dihitung: {detail[:240]}",
            )
        )
        thread.finished.connect(
            lambda thread=thread: self._queue_ui_callback(self._summary_thread_finished, thread)
        )
        self._summary_thread = thread
        thread.start()
        self._update_action_buttons()

    def _on_local_summary_ready(self, conversation_id: str, text: str) -> None:
        self._stop_typing_indicator()
        self._post_local_summary(conversation_id, text)

    def _post_local_summary(self, conversation_id: str, text: str) -> None:
        self.conversation_store.append_message(
            conversation_id,
            "assistant",
            text,
            model=LOCAL_SUMMARY_MODEL,
        )
        if conversation_id == self._active_conversation_id:
            self._render_messages(self.conversation_store.get_messages(conversation_id))
        self._load_conversations_sidebar_only(self._active_conversation_id)
        self.activity_label.setText(
            "Ringkasan dihitung langsung dari dataset aktif tanpa model bahasa."
        )
        self.send_button.setEnabled(not self._is_generating())
        self._update_action_buttons()

    def _summary_thread_finished(self, thread: _DatasetSummaryThread) -> None:
        if self._summary_thread is thread:
            self._summary_thread = None
        thread.deleteLater()
        self.send_button.setEnabled(not self._is_generating())
        self._update_action_buttons()

    def _send_message(self, *, regenerate: bool = False) -> None:
        try:
            self._send_message_impl(regenerate=regenerate)
        except Exception as error:
            detail = str(error).strip() or error.__class__.__name__
            self.activity_label.setText(f"Pesan gagal diproses: {detail[:240]}")
            self.send_button.setEnabled(not self._is_generating())
            self.stop_button.setEnabled(self._is_generating())
            self._update_action_buttons()

    def _send_message_impl(self, *, regenerate: bool = False) -> None:
        if self._is_generating():
            return
        turn_instructions = self._next_turn_instructions
        self._next_turn_instructions = ""
        model_name = str(self.model_combo.currentData() or "").strip()

        conversation_id = self._active_conversation_id
        if conversation_id is None:
            conversation = self.conversation_store.create_conversation()
            conversation_id = conversation.conversation_id
            self._active_conversation_id = conversation_id
        self._mark_temporary_conversation(conversation_id)
        messages = self.conversation_store.get_messages(conversation_id)
        question = ""
        if regenerate:
            last_user = next((message for message in reversed(messages) if message.role == "user"), None)
            if last_user is None:
                return
            question = last_user.content
            trailing = [message for message in messages if message.message_id > last_user.message_id]
            for message in trailing:
                self.conversation_store.delete_message(message.message_id)
            messages = self.conversation_store.get_messages(conversation_id)
        else:
            question = self.message_input.toPlainText().strip()
            if not question:
                return
            self.conversation_store.append_message(conversation_id, "user", question)
            self.message_input.clear()
            messages = self.conversation_store.get_messages(conversation_id)
            self._load_conversations(conversation_id)

        history = [
            {"role": message.role, "content": message.content}
            for message in messages[:-1]
            if message.role in {"user", "assistant"}
        ][-8:]
        if not model_name:
            self._save_chat_settings()
            self._last_response = None
            self._show_sources(())
            answer = _local_test_answer(question)
            # Show user message immediately first, then animate typing delay.
            current_messages = self.conversation_store.get_messages(conversation_id)
            self._render_messages(current_messages)
            self._load_conversations_sidebar_only(conversation_id)
            # Disable send while "typing" animation plays
            self.send_button.setEnabled(False)
            self._pending_local_answer = answer
            self._pending_conversation_id = conversation_id
            # Start the animated typing bubble, deliver reply after 3-4 s
            self._start_typing_indicator()
            import random as _random
            delay_ms = _random.randint(1000, 2000)
            self._typing_timer = QTimer(self)
            self._typing_timer.setSingleShot(True)
            self._typing_timer.timeout.connect(self._deliver_local_answer)
            self._typing_timer.start(delay_ms)
            return
        try:
            self._save_chat_settings()
            include_knowledge_base = self.include_dkb_checkbox.isChecked()
            tool_context = (
                self.tool_context_provider()
                if callable(self.tool_context_provider)
                else None
            )
            tool_registry = build_dora_tool_registry(
                tool_context,
                self.knowledge_base,
                allow_online_research=False,
                include_knowledge_base=include_knowledge_base,
            )
        except Exception as error:
            self.activity_label.setText(f"Konteks DORA tidak dapat dibaca: {error}")
            self.send_button.setEnabled(bool(self.model_combo.currentData()))
            return
        self._streaming_text = ""
        self._streaming_started = False
        self._last_response = None
        self._show_sources(())
        self.activity_label.setText(
            "Mencari konteks DKB dan menyiapkan jawaban lokal..."
            if include_knowledge_base
            else "Menyiapkan jawaban dengan model lokal..."
        )
        self.send_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        if self.compact_mode:
            self.stop_button.show()
        self.refresh_button.setEnabled(False)
        self._update_action_buttons()
        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        embedding_model = self.embedding_combo.currentData() if include_knowledge_base else None
        thread = _ChatThread(
            self.knowledge_base,
            self.llm_manager,
            question=question,
            model=model_name,
            embedding_model=str(embedding_model) if embedding_model else None,
            temperature=self.temperature_spin.value(),
            history=history,
            tool_registry=tool_registry,
            include_knowledge_base=include_knowledge_base,
            custom_instructions="\n\n".join(
                part
                for part in (self.instructions_edit.toPlainText().strip(), turn_instructions)
                if part
            )[:4000],
            cancel_event=cancel_event,
            parent=self,
        )
        thread.delta.connect(
            lambda delta: self._queue_ui_callback(self._on_stream_delta, delta)
        )
        thread.tool_activity.connect(
            lambda name: self._queue_ui_callback(self._on_tool_activity, name)
        )
        thread.completed.connect(
            lambda response: self._queue_ui_callback(self._on_answer_completed, response)
        )
        thread.failed.connect(
            lambda detail: self._queue_ui_callback(self._on_answer_failed, detail)
        )
        thread.finished.connect(
            lambda thread=thread: self._queue_ui_callback(
                self._chat_thread_finished, thread
            )
        )
        self._chat_thread = thread
        thread.start()
        self._update_action_buttons()

    @Slot(str)
    def _on_stream_delta(self, delta: str) -> None:
        self._streaming_text += delta
        if self.compact_mode:
            messages = (
                self.conversation_store.get_messages(self._active_conversation_id)
                if self._active_conversation_id
                else ()
            )
            self._render_messages(messages, streaming_text=self._streaming_text)
            self._streaming_started = True
            return
        if not self._streaming_started:
            self._streaming_started = True
            self.transcript.append("Tanya DORA · sedang menjawab")
        cursor = self.transcript.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(delta)
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()

    @Slot(object)
    def _on_answer_completed(self, response: object) -> None:
        if not isinstance(response, RAGResponse):
            self._on_answer_failed("Respons RAG memiliki format yang tidak dikenal.")
            return
        conversation_id = self._active_conversation_id
        if conversation_id is None:
            return
        self._last_response = response
        self._show_sources(response.sources, response.tool_results)
        if response.answer:
            status = "interrupted" if response.cancelled else "complete"
            saved_sources = tuple(self._serialize_source(source) for source in response.sources)
            saved_sources += tuple(self._serialize_tool_result(result) for result in response.tool_results)
            self.conversation_store.append_message(
                conversation_id,
                "assistant",
                response.answer,
                model=response.model,
                sources=saved_sources,
                status=status,
            )
        self._render_messages(self.conversation_store.get_messages(conversation_id))
        if response.cancelled:
            self.activity_label.setText("Generasi dihentikan. Teks yang sudah dibuat tersimpan.")
        elif not response.grounded and response.answer:
            self.activity_label.setText(
                "Jawaban dibuat model lokal tanpa sumber DKB yang terverifikasi. Periksa fakta penting."
            )
        elif not response.grounded:
            self.activity_label.setText("DKB tidak menemukan sumber relevan untuk jawaban ini.")
        elif response.sources:
            tool_count = len(response.tool_results)
            tool_detail = f" · {tool_count} hasil tool" if tool_count else ""
            self.activity_label.setText(
                f"Jawaban berbasis {len(response.sources)} sumber{tool_detail} · {response.retrieval_mode}"
            )
        elif any(result.provides_evidence for result in response.tool_results):
            tool_names = ", ".join(dict.fromkeys(result.name for result in response.tool_results))
            self.activity_label.setText(f"Jawaban memakai hasil tool DORA: {tool_names}")
        else:
            self.activity_label.setText("DKB dan tool DORA belum memberi bukti yang cukup.")
        # Use sidebar-only refresh to avoid an extra _render_compact_messages call
        # immediately after the one above.  The Ollama path renders chat via streaming
        # deltas already; this call only needs to update the history list title.
        self._load_conversations_sidebar_only(conversation_id)
        self._finish_generation_state()

    @Slot(str)
    def _on_answer_failed(self, detail: str) -> None:
        conversation_id = self._active_conversation_id
        safe_detail = str(detail or "Terjadi kesalahan pada model lokal.").strip()
        if conversation_id and self._streaming_text.strip():
            self.conversation_store.append_message(
                conversation_id,
                "assistant",
                self._streaming_text.strip(),
                model=str(self.model_combo.currentData() or "") or None,
                status="error",
            )
            self._render_messages(self.conversation_store.get_messages(conversation_id))
        self.activity_label.setText(f"Generasi gagal: {safe_detail}")
        self._finish_generation_state()

    def _chat_thread_finished(self, thread: _ChatThread) -> None:
        if self._chat_thread is thread:
            self._chat_thread = None
        self._cancel_event = None
        self._update_action_buttons()
        thread.deleteLater()

    def _finish_generation_state(self) -> None:
        self.send_button.setEnabled(not self._is_generating())
        self.stop_button.setEnabled(False)
        if self.compact_mode:
            self.stop_button.hide()
        self.refresh_button.setEnabled(True)
        self._update_action_buttons()

    @Slot()
    def _stop_generation(self) -> None:
        if self._cancel_event is None:
            return
        self._cancel_event.set()
        self.llm_manager.cancel_generation()
        self.stop_button.setEnabled(False)
        self.activity_label.setText("Menghentikan generasi lokal…")

    @Slot()
    def _regenerate(self) -> None:
        self._send_message(regenerate=True)

    @Slot()
    def _copy_last_answer(self) -> None:
        messages = (
            self.conversation_store.get_messages(self._active_conversation_id)
            if self._active_conversation_id
            else ()
        )
        answer = next((item.content for item in reversed(messages) if item.role == "assistant"), "")
        if answer:
            QApplication.clipboard().setText(answer)
            self.activity_label.setText("Jawaban terakhir disalin ke clipboard.")

    @Slot(str)
    def _on_tool_activity(self, name: str) -> None:
        self.activity_label.setText(f"Menjalankan tool read-only: {name}…")

    def _show_sources(
        self,
        sources: Sequence[Any],
        tool_results: Sequence[ToolExecution] = (),
    ) -> None:
        self.source_list.clear()
        source_items = []
        for source in sources:
            if isinstance(source, Mapping):
                source_id = str(source.get("source_id") or "S")
                citation = str(source.get("citation") or source.get("title") or "Sumber DKB")
                detail = source.get("excerpt")
                if not detail and "result" in source:
                    detail = json.dumps(source["result"], ensure_ascii=False, indent=2)
                item = QListWidgetItem(f"[{source_id}] {citation}")
                item.setData(Qt.UserRole, str(detail or "Metadata sumber tersedia."))
            else:
                result = getattr(source, "result", None)
                if result is None:
                    continue
                source_id = str(getattr(source, "source_id", ""))
                citation = str(getattr(source, "citation", ""))
                item = QListWidgetItem(f"[{source_id}] {citation}")
                item.setData(Qt.UserRole, str(result.text))
            item.setToolTip(citation)
            self.source_list.addItem(item)
            source_items.append(item)
        for execution in tool_results:
            label = (
                "Online · OpenAlex/Crossref"
                if execution.name == "search_academic_papers"
                else f"DORA · {execution.name}"
            )
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, execution.to_json())
            item.setToolTip(
                "Hasil pencarian paper online" if execution.name == "search_academic_papers"
                else "Hasil tool read-only DORA"
            )
            self.source_list.addItem(item)
            source_items.append(item)
        if not source_items:
            self.source_list.addItem("Belum ada sumber yang digunakan.")
            self.source_detail.setText("Sumber yang dipakai akan muncul di sini.")
        else:
            self.source_list.setCurrentRow(0)

    @Slot(QListWidgetItem, QListWidgetItem)
    def _on_source_selected(self, current: QListWidgetItem | None, _previous) -> None:
        if current is not None and current.data(Qt.UserRole):
            text = str(current.data(Qt.UserRole))
            if text.startswith("{"):
                try:
                    text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
                except (TypeError, ValueError):
                    pass
            self.source_detail.setText(text[:900] + ("…" if len(text) > 900 else ""))

    @staticmethod
    def _serialize_source(source: Any) -> dict[str, Any]:
        result = source.result
        return {
            "source_id": source.source_id,
            "citation": source.citation,
            "title": result.title,
            "author_or_org": result.author_or_org,
            "year": result.publication_year,
            "page_or_section": result.page_or_section,
            "doi": result.doi,
            "source_url": result.source_url,
            "excerpt": result.text[:2000],
            "relevance_score": result.relevance_score,
        }

    @staticmethod
    def _serialize_tool_result(execution: ToolExecution) -> dict[str, Any]:
        return {
            "source_id": "ONLINE" if execution.name == "search_academic_papers" else "DORA",
            "citation": (
                "OpenAlex and Crossref search results"
                if execution.name == "search_academic_papers"
                else f"DORA read-only tool: {execution.name}"
            ),
            "tool": execution.name,
            "arguments": execution.arguments,
            "result": execution.result,
            "success": execution.success,
        }

    def _update_action_buttons(self) -> None:
        generating = self._is_generating()
        has_conversation = self._selected_conversation() is not None
        messages = (
            self.conversation_store.get_messages(self._active_conversation_id)
            if self._active_conversation_id
            else ()
        )
        self.rename_button.setEnabled(has_conversation and not self._is_generating())
        self.delete_button.setEnabled(has_conversation and not self._is_generating())
        self.new_conversation_button.setEnabled(not generating)
        self.summarize_button.setEnabled(not generating)
        if self.compact_mode:
            self.header_new_conversation_button.setEnabled(not generating)
        self.history_list.setEnabled(not generating)
        self.copy_button.setEnabled(
            any(message.role == "assistant" for message in messages)
        )
        self.regenerate_button.setEnabled(
            bool(messages)
            and any(message.role == "user" for message in messages)
            and not generating
        )

    def _is_generating(self) -> bool:
        # Also treat the local-mode typing delay as "generating" so that
        # the send button stays disabled and re-send is blocked.
        if self._typing_timer is not None and self._typing_timer.isActive():
            return True
        # Busy until _summary_thread_finished clears it, so the result callback
        # queued after the worker exits cannot race a new message.
        if self._summary_thread is not None:
            return True
        return self._chat_thread is not None and self._chat_thread.isRunning()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.compact_mode and self.message_list_layout is not None:
            # Use a flag to avoid stacking multiple pending timer callbacks when
            # many resize events fire in quick succession (e.g. during layout
            # geometry passes triggered by _render_compact_messages itself).
            if not getattr(self, "_resize_render_pending", False):
                self._resize_render_pending = True
                QTimer.singleShot(0, self, self._render_compact_messages_from_state)
        narrow = logical_width(event.size().width()) < 900
        self.source_detail.setVisible(not narrow)
        if narrow:
            self.source_detail.setText("Pilih sumber untuk melihat kutipan.")

    def _render_compact_messages_from_state(self) -> None:
        self._resize_render_pending = False
        if not self.compact_mode or self._is_shutting_down:
            return
        messages = (
            self.conversation_store.get_messages(self._active_conversation_id)
            if self._active_conversation_id
            else ()
        )
        self._render_compact_messages(
            messages,
            streaming_text=self._streaming_text if self._is_generating() else "",
        )

    def apply_scale(self, _scale=None) -> None:
        if self.compact_mode:
            self.layout().setContentsMargins(ui_px(12), ui_px(10), ui_px(12), ui_px(12))
            self._position_compact_overlay()
        else:
            self.layout().setContentsMargins(ui_px(26), ui_px(18), ui_px(26), ui_px(24))

    @Slot()
    def shutdown(self) -> None:
        if self._shutdown_complete:
            return
        self._is_shutting_down = True
        try:
            self.message_input.textChanged.disconnect(self._fit_input_height_hook)
        except (RuntimeError, TypeError):
            pass
        if self._cancel_event is not None:
            self._cancel_event.set()
        try:
            self.llm_manager.cancel_generation()
        except Exception:
            pass
        thread = self._chat_thread
        if thread is not None and thread.isRunning():
            thread.wait()
        model_thread = self._model_thread
        if model_thread is not None and model_thread.isRunning():
            model_thread.wait()
        summary_thread = self._summary_thread
        if summary_thread is not None and summary_thread.isRunning():
            summary_thread.wait()
        # Cancel any pending typing-delay timer
        if self._typing_timer is not None:
            self._typing_timer.stop()
            self._typing_timer = None
        self._stop_typing_indicator()
        failed_ids = []
        for conversation_id in tuple(self._temporary_conversation_ids):
            try:
                self.conversation_store.delete_conversation(conversation_id)
            except Exception:
                failed_ids.append(conversation_id)
        self._temporary_conversation_ids = set(failed_ids)
        self._persist_temporary_conversation_ids()
        if self._owns_manager:
            try:
                self.llm_manager.close()
            except Exception:
                pass
        self._shutdown_complete = True

