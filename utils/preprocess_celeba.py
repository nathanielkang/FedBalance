import os
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
from tqdm import tqdm

def preprocess_celeba(data_dir='./data/celeba', img_dir='img_align_celeba', attr_file='list_attr_celeba.txt'):
    """Preprocess CelebA dataset for binary classification."""
    print("Preprocessing CelebA dataset...")
    
    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)
    
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((64, 64)),  # Resize images to 64x64
        transforms.ToTensor()
    ])
    
    # Read attribute file
    attr_path = os.path.join(data_dir, attr_file)
    if not os.path.exists(attr_path):
        raise FileNotFoundError(f"Attribute file not found at {attr_path}")
    
    # Read attributes (we'll use 'Smiling' attribute for binary classification)
    df = pd.read_csv(attr_path, delim_whitespace=True, skiprows=1)
    df.columns = ['image_id'] + list(df.columns[1:])
    
    # Convert -1 to 0 for binary classification
    df['Smiling'] = (df['Smiling'] + 1) // 2
    
    # Split into train and test
    train_size = int(0.8 * len(df))
    train_df = df[:train_size]
    test_df = df[train_size:]
    
    # Process images
    img_dir_path = os.path.join(data_dir, img_dir)
    if not os.path.exists(img_dir_path):
        raise FileNotFoundError(f"Image directory not found at {img_dir_path}")
    
    def process_split(split_df, split_name):
        print(f"Processing {split_name} split...")
        data = []
        labels = []
        
        for _, row in tqdm(split_df.iterrows(), total=len(split_df)):
            img_path = os.path.join(img_dir_path, row['image_id'])
            if not os.path.exists(img_path):
                print(f"Warning: Image not found: {img_path}")
                continue
                
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img)
            data.append(img_tensor)
            labels.append(row['Smiling'])
        
        # Stack tensors
        data = torch.stack(data)
        labels = torch.tensor(labels)
        
        # Save processed data
        save_path = os.path.join(data_dir, f'celeba_{split_name}.pt')
        torch.save((data, labels), save_path)
        print(f"Saved {split_name} split to {save_path}")
    
    # Process both splits
    process_split(train_df, 'train')
    process_split(test_df, 'test')
    
    print("CelebA preprocessing completed!")

if __name__ == "__main__":
    preprocess_celeba() 