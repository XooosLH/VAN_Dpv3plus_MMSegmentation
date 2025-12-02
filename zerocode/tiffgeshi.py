from PIL import Image


def png_to_tiff_with_dpi(png_path, tiff_path):
    with Image.open(png_path) as img:
        # 获取原始DPI（默认72）
        original_dpi = img.info.get('dpi', (72, 72))
        print(f"Original DPI: {original_dpi}")

        # 修正后的保存参数（移除quality）
        img.save(
            tiff_path,
            format="TIFF",
            compression="tiff_deflate",  # 或改用其他TIFF压缩方式
            dpi=original_dpi
        )

    # 验证输出
    with Image.open(tiff_path) as tiff_img:
        print(f"Converted DPI: {tiff_img.info['dpi']}")


# 使用示例
png_to_tiff_with_dpi(r"C:\Users\JustinBieber\Desktop\论文图集\zhexian.png", r"C:\Users\JustinBieber\Desktop\论文图集\zhexian.tiff")

