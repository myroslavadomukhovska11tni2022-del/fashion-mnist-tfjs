# 🚀 Класифікатор одягу (Fashion MNIST + TensorFlow.js)

[![Demo](https://img.shields.io/badge/Demo-Live-green)](https://myroslavadomukhovska11tni2022-del.github.io/fashion-mnist-tfis/web/)

## 📖 Опис
Навчальний веб-додаток для розпізнавання 10 категорій одягу з датасету Fashion MNIST безпосередньо у браузері користувача. Проєкт охоплює повний цикл: EDA у Google Colab, навчання CNN-моделі, експорт моделі у формат TensorFlow.js та публікацію інтерфейсу на GitHub Pages.

## ✨ Функціональність
- ✅ Дослідження датасету та збереження графіків і метрик у `data/`[cite: 4]
- ✅ Навчання CNN-моделі та збереження чекпойнтів/SavedModel у `models/`[cite: 4]
- ✅ Завантаження фото одягу та малювання силуетів на полотні у браузері
- ✅ Відображення ймовірностей для всіх 10 класів і візуалізація входу 28×28

## 🛠️ Технології
- Python 3.10+ / TensorFlow 2.15+ / Keras
- TensorFlow.js 4.x / HTML5 / CSS3 / JavaScript
- GitHub Pages

## 🚀 Швидкий старт
```bash
git clone [https://github.com/myroslavadomukhovska11tni2022-del/fashion-mnist-tfis.git](https://github.com/myroslavadomukhovska11tni2022-del/fashion-mnist-tfis.git)
cd fashion-mnist-tfis/web
python -m http.server 8000
