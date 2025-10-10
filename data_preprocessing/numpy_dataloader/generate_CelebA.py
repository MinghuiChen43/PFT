import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torch

att_list = ['5_o_Clock_Shadow',
 'Arched_Eyebrows',
 'Attractive',
 'Bags_Under_Eyes',
 'Bald',
 'Bangs',
 'Big_Lips',
 'Big_Nose',
 'Black_Hair',
 'Blond_Hair',
 'Blurry',
 'Brown_Hair',
 'Bushy_Eyebrows',
 'Chubby',
 'Double_Chin',
 'Eyeglasses',
 'Goatee',
 'Gray_Hair',
 'Heavy_Makeup',
 'High_Cheekbones',
 'Male',
 'Mouth_Slightly_Open',
 'Mustache',
 'Narrow_Eyes',
 'No_Beard',
 'Oval_Face',
 'Pale_Skin',
 'Pointy_Nose',
 'Receding_Hairline',
 'Rosy_Cheeks',
 'Sideburns',
 'Smiling',
 'Straight_Hair',
 'Wavy_Hair',
 'Wearing_Earrings',
 'Wearing_Hat',
 'Wearing_Lipstick',
 'Wearing_Necklace',
 'Wearing_Necktie',
 'Young']

class CelebA(Dataset):
    def __init__(self, dataframe, image_feature, target_id,sensi_id,sensi_index_list, transform=None, sensi=None, target=None):
        self.dataframe = dataframe
        self.image_feature = image_feature
        self.target_id = target_id
        self.transform = transform
        self.file_names = dataframe.index
        self.target_index = target_id
        self.sensi_id = sensi_id
        self.sensi_index_list = sensi_index_list
        self.labels = dataframe.values.astype(float)
        

        if sensi is not None:
            if target is not None:
                label_np = self.labels
                gender_idx = np.where(label_np[:, sensi_id] == sensi)[0]
                target_idx = np.where(label_np[:, target_id] == target)[0]
                idx = list(set(gender_idx) & set(target_idx))
                self.file_names = self.file_names[idx]
            else:
                label_np = self.labels
                gender_idx = np.where(label_np[:, sensi_id] == sensi)[0]
                self.file_names = self.file_names[gender_idx]
                self.labels = np.concatenate(dataframe.labels.values[gender_idx]).astype(float)

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, index):

        key = self.file_names[index]
        label = self.dataframe.loc[key].values
        img, target = Image.fromarray(self.image_feature[key][()]), float(label[self.target_index])
        if self.transform is not None:
            img = self.transform(img)
        output_list = [img, torch.as_tensor(target)]
        for index in self.sensi_index_list:
            output_list.append(torch.as_tensor(float(label[index])))
        return output_list

class CelebaDatasetWithsensi(torch.utils.data.Dataset):
    """Celeba dataloader, output image, target and weight for this sample"""
    
    def __init__(self, key_list, image_feature,df_use, target_index,sensi_index_list, transform=None):
        """
        sensi_index_list: index of the sensitive attribute
        """
        self.key_list = key_list
        self.df_use = df_use
        self.image_feature = image_feature
        self.target_index = target_index
        self.transform = transform
        self.sensi_index_list = sensi_index_list

    def __getitem__(self, index):
        key = self.key_list[index]
        label = self.df_use.loc[key].values
        img, target = Image.fromarray(self.image_feature[key][()]), float(label[self.target_index])
        
        if self.transform is not None:
            img = self.transform(img)
        output_list = [img, torch.as_tensor(target)]
        for index in self.sensi_index_list:
            output_list.append(torch.as_tensor(float(label[index])))
        return output_list
    def __len__(self):
        return len(self.key_list)


def get_loader(df, image_feature, target_name,sensi_name, batch_size,sensi_index_list, transform = None, gender=None, target=None,att_list = None,train = True):
    dl =  CelebA(df, image_feature, int(att_list.index(target_name)), int(att_list.index(sensi_name)),sensi_index_list,transform=transform, sensi=gender, target=target)

    if train:
        dloader = torch.utils.data.DataLoader(dl, shuffle=True, batch_size=batch_size, num_workers=3, drop_last=True)
    else:
        dloader = torch.utils.data.DataLoader(dl, shuffle=False, batch_size=batch_size, num_workers=3)

    return dloader


def dataloader_fair(data_iter_00,data_iter_01,data_iter_10,data_iter_11):
    # data_iter = iter(dataloader)
    
    inputs_00, target_00,sensi_00 = data_iter_00.next()
    inputs_01, target_01,sensi_01 = data_iter_01.next()
    inputs_10, target_10,sensi_10 = data_iter_10.next()
    inputs_11, target_11,sensi_11 = data_iter_11.next()

    inputs_00, inputs_01 = inputs_00, inputs_01
    inputs_10, inputs_11 = inputs_10, inputs_11
    target_00, target_01 = target_00.float(), target_01.float()
    target_10, target_11 = target_10.float(), target_11.float()
    sensi_00, sensi_01 = sensi_00.float(), sensi_01.float()
    sensi_10, sensi_11 = sensi_10.float(), sensi_11.float()

    inputs_0_ = [inputs_00, inputs_01]
    inputs_1_ = [inputs_10, inputs_11]

    inputs = torch.cat((inputs_00, inputs_01, inputs_10, inputs_11), 0)
    target = torch.cat((target_00, target_01, target_10, target_11), 0)
    sensi = torch.cat((sensi_00, sensi_01, sensi_10, sensi_11), 0)
    return inputs_0_,inputs_1_,inputs,target,sensi

def get_loader_all(df_sample,tar_name,sensi_name,sensi_index_list,image_feature,tfms,att_list):
    train_dataloader = get_loader(df_sample[:int(len(df_sample)*0.8)], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms,att_list = att_list)
    valid_dataloader = get_loader(df_sample[int(len(df_sample)*0.8):int(len(df_sample)*0.9)],  image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms,att_list = att_list)
    test_dataloader = get_loader(df_sample[int(len(df_sample)*0.9):],  image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms,att_list = att_list)
    train_dataloader_00 = get_loader(df_sample[:int(len(df_sample)*0.8)], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=0, target=0,att_list = att_list)
    train_dataloader_01 = get_loader(df_sample[:int(len(df_sample)*0.8)], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=0, target=1,att_list = att_list)
    train_dataloader_10 = get_loader(df_sample[:int(len(df_sample)*0.8)], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=1, target=0,att_list = att_list)
    train_dataloader_11 = get_loader(df_sample[:int(len(df_sample)*0.8)], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=1, target=1,att_list = att_list)

    valid_dataloader_00 = get_loader(df_sample[int(len(df_sample)*0.8):int(len(df_sample)*0.9)], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=0, target=0,att_list = att_list)
    valid_dataloader_01 = get_loader(df_sample[int(len(df_sample)*0.8):int(len(df_sample)*0.9)], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=0, target=1,att_list = att_list)
    valid_dataloader_10 = get_loader(df_sample[int(len(df_sample)*0.8):int(len(df_sample)*0.9)], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=1, target=0,att_list = att_list)
    valid_dataloader_11 = get_loader(df_sample[int(len(df_sample)*0.8):int(len(df_sample)*0.9)], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=1, target=1,att_list = att_list)

    test_dataloader_00 = get_loader(df_sample[int(len(df_sample)*0.9):], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=0, target=0,att_list = att_list)
    test_dataloader_01 = get_loader(df_sample[int(len(df_sample)*0.9):], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=0, target=1,att_list = att_list)
    test_dataloader_10 = get_loader(df_sample[int(len(df_sample)*0.9):], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=1, target=0,att_list = att_list)
    test_dataloader_11 = get_loader(df_sample[int(len(df_sample)*0.9):], image_feature,tar_name, sensi_name,64,sensi_index_list,transform=tfms, gender=1, target=1,att_list = att_list)

    return [train_dataloader,train_dataloader_00,train_dataloader_01,train_dataloader_10,train_dataloader_11],[valid_dataloader,valid_dataloader_00,valid_dataloader_01,valid_dataloader_10,valid_dataloader_11],[test_dataloader,test_dataloader_00,test_dataloader_01,test_dataloader_10,test_dataloader_11]

if __name__ == "__main__":
    CelebaDatasetWithsensi