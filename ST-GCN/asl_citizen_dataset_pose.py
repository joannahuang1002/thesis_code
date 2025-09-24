import csv
import glob
import numpy as np
import torch
import torch.utils.data as data_utl
import os

# downsample frames
def downsample(frames, max_frames):
    length = frames.shape[0]
    increment = max_frames / length
    if increment > 1.0:
        increment = 1.0
    curr_increment = 0
    curr_frame = 0
    new_frames = []
    for f in frames:
        curr_increment += increment
        if curr_increment > curr_frame:
            curr_frame += 1
            new_frames.append(f)
    if len(new_frames) > max_frames:
        new_frames = new_frames[:max_frames]
    return np.array(new_frames)


class ASLCitizen(data_utl.Dataset):
    def __init__(self, datadir, video_file=None, gloss_dict=None, transforms=None, pose_map_file=None):
        self.max_frames = 128
        self.transforms = transforms
        self.pose_paths = []
        self.video_info = []
        self.labels = []

    
        if datadir and not datadir.endswith('/'):
            datadir = datadir + '/'

        # init gloss dict
        if not gloss_dict:
            self.gloss_dict = {}
            gloss_list = []
            with open(video_file, 'r') as file:
                reader = csv.reader(file)
                next(reader, None)
                for row in reader:
                    g = row[2].strip()
                    if g not in gloss_list:
                        gloss_list.append(g)
            gloss_list.sort()
            for i, g in enumerate(gloss_list):
                self.gloss_dict[g] = i
        else:
            self.gloss_dict = gloss_dict

        # load pose map
        vid_to_pose = {}
        with open(pose_map_file, "r") as file:
            reader = csv.reader(file)
            for row in reader:
                vid_fname = row[0].strip().replace('\ufeff','').replace('"','').replace("'","")
                pose_fname = row[1].strip().replace('"','').replace("'","")

                base = os.path.basename(vid_fname)
                stem = os.path.splitext(base)[0]
                vid_to_pose[vid_fname] = pose_fname
                vid_to_pose[base] = pose_fname
                vid_to_pose[stem] = pose_fname

        # parse csv
        with open(video_file, 'r') as file:
            reader = csv.reader(file)
            next(reader, None)
            for row in reader:
                vid_fname = row[1].strip().replace('\ufeff','').replace('"','').replace("'","")
                base = os.path.basename(vid_fname)
                stem = os.path.splitext(base)[0]
                for key in (vid_fname, base, stem):
                    if key in vid_to_pose:
                        pose_fname = vid_to_pose[key]
                        break
                else:
                    raise KeyError(f" cannot find: {vid_fname}")

                self.pose_paths.append(datadir + pose_fname)
                self.video_info.append(row)
                g = row[2].strip()
                self.labels.append(self.gloss_dict[g])

    def __getitem__(self, index):
        pose_path = self.pose_paths[index]

        # one-hot label
        l = self.labels[index]
        label = np.zeros(len(self.gloss_dict))
        label[l] = 1

        # load pose data
        data0 = np.load(pose_path)
        length = data0.shape[0]
        if length > self.max_frames:
            data0 = downsample(data0, self.max_frames)
        if length < self.max_frames:
            data0 = np.pad(data0, ((0, self.max_frames - length), (0, 0), (0, 0)))

        # normalize by shoulder distance
        shoulder_l = data0[:, 11, :]
        shoulder_r = data0[:, 12, :]
        center = np.mean((shoulder_r + shoulder_l) / 2, axis=0)
        mean_dist = np.mean(np.sqrt(((shoulder_l - shoulder_r) ** 2).sum(-1)))
        if mean_dist != 0:
            scale = 1.0 / mean_dist
            data0 = (data0 - center) * scale

        # select subset keypoints
        keypoints = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46,
                     49, 50, 53, 54, 58, 59, 62, 63, 66, 67, 70, 71, 74]
        data0 = data0[:, 0:75, :]
        posedata = data0[:, 0:33, :]
        rhdata = data0[:, 33:54, :]
        lhdata = data0[:, 54:, :]
        data = np.concatenate([posedata, lhdata, rhdata], axis=1)
        data = data[:, keypoints, :]
        data = np.transpose(data, (2, 0, 1))

        ret_img = torch.from_numpy(data)
        if self.transforms:
            ret_img = self.transforms(ret_img)

        name = self.video_info[index]
        name_dict = {'user': name[0], 'filename': name[1], 'gloss': name[2]}

        return ret_img.double(), name_dict, torch.tensor(label, dtype=torch.float)

    def __len__(self):
        return len(self.pose_paths)
