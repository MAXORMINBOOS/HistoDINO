import os

def remove_mask_from_filenames(folder_path):
    """递归移除文件夹及其子文件夹中所有文件名中的_mask字段"""
    # 确保文件夹路径存在
    if not os.path.exists(folder_path):
        print(f"文件夹路径 {folder_path} 不存在")
        return
    
    # 遍历文件夹中的所有内容
    for root, dirs, files in os.walk(folder_path):
        for filename in files:
            if '_mask' in filename:
                # 构建原始文件的完整路径
                old_path = os.path.join(root, filename)
                # 构建新文件名（移除_mask）
                new_filename = filename.replace('_mask', '')
                # 构建新文件的完整路径
                new_path = os.path.join(root, new_filename)
                
                try:
                    # 重命名文件
                    os.rename(old_path, new_path)
                    print(f"已将文件 {old_path} 重命名为 {new_path}")
                except Exception as e:
                    print(f"重命名文件 {old_path} 时发生错误: {str(e)}")

if __name__ == "__main__":
    # 使用示例
    folder_path = '/root/autodl-tmp/Path_dinov3/dataset'
    remove_mask_from_filenames(folder_path)
