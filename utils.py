import os, glob, time
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import pandas as pd
import cv2
from numpy.fft import fftshift, fft
from scipy.signal import lfilter, firwin
from scipy.signal import resample
from ultralytics import YOLO

#%%
# For Preprocessing
def standard_norm(data, axis = 0):
    m = np.mean(data, axis = axis, keepdims= True)
    st = np.std(data, axis = axis, keepdims= True)
    data -= m; data /= st
    return data, m, st

def min_max_norm(data, axis=0):
    minVal = np.min(data, axis=axis)
    maxVal = np.max(data, axis=axis)
    norm_data = (data - minVal) / (maxVal - minVal)
    return norm_data, minVal, maxVal

def simple_mov_avg(data, window, axis=1):
    result = np.zeros(data.shape)
    if axis == 0:
        data = np.transpose(data)

    for i in range(data.shape[1]):
        result[:,i] = np.convolve(data[:,i], np.ones(window), 'same')
        result[:,i] /= window
    return result

def remov_clutter(data, window):
    avg = simple_mov_avg(data, window)
    clutter_removal = data - avg
    std = np.std(clutter_removal[window//2:-window//2], axis = 0)
    max_std_index = np.argmax(std)
    return clutter_removal, max_std_index

def stack_frames(data, window, sliding):
    num_slide = (data.shape[0] - window) // sliding + 1
    stacked_data = []
    for i in range(num_slide):
        stacked_data.append(data[i*sliding:i*sliding+window])
    return np.array(stacked_data)

def magnitude_response(x, fs):
    N = len(x)
    freqs = np.fft.rfftfreq(N, 1/fs)
    magnitude = np.abs(np.fft.rfft(x)) / N  # Normalize magnitude
    return freqs, magnitude

def BPF(x, fl, fh, order):
    b = firwin(order+1, [fl, fh], window = ('gaussian', order/5), pass_zero = False)
    y = lfilter(b, 1.0, x-np.mean(x))
    return y

def limit_range(max_std_idx, D, L):
    if max_std_idx - D < 0:
        ids = 0; idn = ids + 2*D
    elif max_std_idx + D > L:
        idn = L; ids = idn - 2*D
    else:
        ids = max_std_idx-D; idn = max_std_idx+D

    return ids, idn

class _FFT_:
    """
    Performed Discrete Fast Fourier Transform
    """
    def __init__(
            self,
            Nc: int,    ### No. of Chirp Loops
            Ns: int     ### Number ADC samples
            ):
        self.adc_bit = 16
        self.Ns = Ns
        self.Nc = Nc
        self.Nt = 3                          ## Number of transmit antennas
        self.Nr = 4                          ## Number of received antennas
        self.vir_an = self.Nt * self.Nr
        self.num_angle_bins = Nc
        self.win1D_Ns = np.blackman(self.Ns) ## Recommend using Blackman window
        self.win1D_Nc = np.hanning(self.Nc)  ## Recommend using Hanning window

    # RANGE PROFILE
    def fft_1D(
            self,
            adc_data
            ):
        """
        Perform 1D FFT on complex-format ADC data.
        Args:
            adc_data (ndarray): [Nr, Nc, Ns] Format raw data in frame.
        Returns:
            [Nr, Nc, Ns] (ndarray): Range bin data in dB
        """
        windowing2D = np.multiply(adc_data, self.win1D_Ns)
        out_fft1D   = fft(windowing2D, axis = 2)
        # fft_shift = np.abs(fftshift(out_fft1D, axes=(2,)))
        # out_dB = 20*np.log10(fft_shift)

        return out_fft1D

    # DOPPLER FFT RANGE-VELOCITY PROFILE
    def fft_2D(
            self,
            adc_data,
            win_1D_fuc = True,
            win_2D_fuc = True
            ):
        """
        Perform 2D FFT on complex-format 1D FFT .

        Parameters
        ----------
        adc_data : (ndarray): [Nr, Nc, Ns] Format raw data in frame.
        win_1D_fuc : bool, The default is False. The window function samples
        win_2D_fuc : bool, The default is False. The window function chirps

        Returns
        -------
        TYPE
            output FFT-2D [Nr, IQ, Ns, Nc]

        """
        #% Fast-time Processing (across samples)
        windowing1D = np.multiply(adc_data, self.win1D_Ns)
        if win_1D_fuc:
            out_fft1D   = fft(windowing1D, axis = 2)
        else:
            out_fft1D   = fft(adc_data, axis = 2)
        #% Remove zero-Doppler (back-ground data)
        out_fft1D = self.MTI(out_fft1D)
        #% Slow-time Processing (across chirps)
        windowing2D = np.multiply(out_fft1D.transpose(0, 2, 1),
                                  self.win1D_Nc)
        if win_2D_fuc:
            out_fft2D   = fft(windowing2D, axis = 2)
        else:
            out_fft2D   = fft(out_fft1D, axis = 1).transpose(0, 2, 1)
        fft_shift = fftshift(out_fft2D) + 1e-9
        # fft_shift =out_fft2D
        return np.array([[fft_shift[0].real, fft_shift[0].imag],
                         [fft_shift[1].real, fft_shift[1].imag],
                         [fft_shift[2].real, fft_shift[2].imag],
                         [fft_shift[3].real, fft_shift[3].imag]],
                        dtype = np.float32)

    # Static clutter removal
    def MTI(
            self,
            data
            ):
        """
        Once the active chirp time of the frame is complete, the interframe
        processing can begin, starting with static clutter removal.
        1D FFT data is averaged across all chirps for a single Virtual Rx antenna.
        This average is then subtracted from each chirp from the Virtual Rx antenna.
        This cleanly removes the static information from the signal,
        leaving only the signals returned from moving objects.

        Parameters
        ----------
        data : (complex64) FFT - 1D output.

        Returns
        -------
        None.
        """
        Xnr = (1/(self.Nc)) * np.sum(data, axis = 1, keepdims=True)
        Xncr= data - Xnr

        return Xncr
    
    def pre_processing(
            self,
            adcData,
            fft = True
            ):

        adcData = np.reshape(
            adcData,
            (8, self.Nc * self.Ns),
            order = 'F'
            )
        adcData = adcData[[0, 1, 2, 3], :] + \
             1j * adcData[[4, 5, 6, 7], :]
        adcData = np.array(
            [
                 np.reshape(
                 adcData[0],
                 (self.Nc, self.Ns)
                 ),
             np.reshape(
                 adcData[1],
                 (self.Nc, self.Ns)
                 ),
             np.reshape(
                 adcData[2],
                 (self.Nc, self.Ns)
                 ),
             np.reshape(
                 adcData[3],
                 (self.Nc, self.Ns)
                 )
             ]
            )

        if fft:
            return self.fft_2D(adcData)

        return adcData
    def load_data(self, file_name_list):
        Dataset=[]
        for i in range (len(file_name_list)):
            hf= h5py.File(file_name_list[i],'r')
            sub_dataset=[]
            for i in range(len(hf.keys())):
                X = np.array(hf.get(str(i))).reshape(65536,1)
                data= self.pre_processing(X,fft=True)
                sub_dataset.append(data)
            Dataset.append(sub_dataset)

        return Dataset


class PPGProcessor:
    '''
    Get PPG signal after BPF within 0.5 - 2Hz, min max norm
    Output shape: (15 300,)
    '''
    def __init__(self, ppg_files, band_pass=[0.5, 2]):
        self.ppg_files = ppg_files
        self.high_pass = band_pass[0]
        self.low_pass = band_pass[1]

    def filter_ppg(self, file):
        ppg_raw = np.array(pd.read_csv(file), dtype=np.float32)
        fps = ppg_raw.shape[0] / 60
        fl = self.high_pass / (fps / 2)
        fh = self.low_pass / (fps / 2)
        ppg_bpf = BPF(ppg_raw[:,0], fl, fh, 32)
        ppg_bpf = np.array(ppg_bpf, dtype=np.float32)
        ppg_bpf = (ppg_bpf - np.min(ppg_bpf)) / (np.max(ppg_bpf) - np.min(ppg_bpf))
        
        return ppg_bpf

    def load_data(self):
        all_data = [self.filter_ppg(file) for file in self.ppg_files]
        return all_data
    

class CameraProcessor:
    '''
    Get RGB images of faces extracted by YoloV8, norm by 1/255, resize to 80x80
    Output shape: (1200, 80, 80, 3)
    '''
    def __init__(self, camera_files, size=(80, 80)):
        self.camera_files = camera_files
        self.size = size
        model_path = './yolov8_face_model.pt'
        self.model = YOLO(model_path)

    def extract_face(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []

        total_frames_cam = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        _, frame_cam = cap.read()
        frame_cam=cv2.cvtColor(frame_cam, cv2.COLOR_BGR2RGB)
        results = self.model(frame_cam, verbose=False)
        result = results[0]
        boxes = result.boxes
        x1, y1, x2,y2 = int(boxes.xyxy[0,0]), int(boxes.xyxy[0,1]), int(boxes.xyxy[0,2]), int(boxes.xyxy[0,3])

        for i in range(total_frames_cam):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            _, frame = cap.read()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_extracted = rgb[y1:y2, x1:x2]
            face_extracted = face_extracted.astype(np.float32) / 255.0
            face_extracted = cv2.resize(face_extracted, self.size)
            frames.append(face_extracted)

        cap.release()
        return np.array(frames)

    def load_data(self):
        all_data = [self.extract_face(file) for file in self.camera_files]
        return all_data


class UWBProcessor:
    '''
    Get Novelda and UMAIN signals, after removing clutter, limiting range to 30cm around person location, min max norm
    Output shape: Novelda (1200, 90), UMAIN (1200, 30)
    '''
    def __init__(self, uwb_files, radar_name):
        self.uwb_files = uwb_files
        self.D = 45 if radar_name == 'novelda' else 15  # 30cm around person location

    def locate_person(self, file):
        uwb_raw = np.array(pd.read_csv(file), dtype=np.float32)
        L = uwb_raw.shape[1]
        uwb_remove_clutter, max_std_idx = remov_clutter(uwb_raw, window=20)
        ids, idn = limit_range(max_std_idx, self.D, L)
        uwb_person = uwb_remove_clutter[:,ids:idn]
        uwb_person = np.array(uwb_person, dtype=np.float32)
        uwb_person = (uwb_person - np.min(uwb_person)) / (np.max(uwb_person) - np.min(uwb_person))

        return uwb_person

    def load_data(self):
        all_data = [self.locate_person(file) for file in self.uwb_files]
        return all_data
    

class DCAProcessor:
    '''
    Get DCA signals, after removing clutter, limiting range around person location, min max norm
    Output shape: (1200, 8, 20, 128)
    '''

    def __init__(self, dca_files, Ns=64, Nc=128):
        self.dca_files = dca_files
        self.Ns = Ns
        self.Nc = Nc
        self.fft = _FFT_(self.Nc, self.Ns)
        self.D = 10

    def locate_person(self, file):
        pre = self.fft.load_data([file])
        dca_raw = np.array(pre[0])
        dca_person = []
        for rx in range(4):
            for iq in range(2):
                dca_ = dca_raw[:, rx, iq]
                frame_chosen = np.random.choice(np.arange(0, dca_.shape[0]))
                max_std_range = np.argmax(np.std(dca_[frame_chosen], axis=1))
                # max_std_velo = np.argmax(np.std(dca_[frame_chosen], axis=0))
                range_min, range_max = limit_range(max_std_range, self.D, self.Ns)
                dca_norm = (dca_ - np.min(dca_)) / (np.max(dca_) - np.min(dca_))
                dca_person.append(dca_norm[:, range_min:range_max, :])

        return np.array(dca_person).transpose(1, 0, 2, 3)

    def load_data(self):
        all_data = [self.locate_person(file) for file in self.dca_files]
        return all_data


def get_avi_csv_pairs_person(folders_path, range='_0.5_', scenario='ideal', repeat='repeat1'):
    '''
    Get pairs of files: avi, PPG, Novelda, UMAIN, DCA of 1 person
    scenario: "ideal", "phonecam0"....
    '''
    pairs_train = []
    # i = -1
    ppg=[]
    novelda=[]
    umain=[]
    dca=[]

    folder_path = folders_path
    avi_files = [f for f in glob.glob(os.path.join(folder_path, '*_rgb.avi')) if scenario in f]
    avi_files = [f for f in avi_files if range in f]
    avi_files = [f for f in avi_files if repeat in f]
    print('Number of extracting files:', len(avi_files))
    for avi_file in avi_files:
        base_name = os.path.splitext(os.path.basename(avi_file))[0].replace('_rgb', '')

        ppg_file_pattern = os.path.join(folder_path, f'{base_name}*PPG.csv')
        ppg_files = glob.glob(ppg_file_pattern)

        novelda_file_pattern = os.path.join(folder_path, f'{base_name}*NOVELDA.csv')
        novelda_files = glob.glob(novelda_file_pattern)

        umain_file_pattern = os.path.join(folder_path, f'{base_name}*UMAIN.csv')
        umain_files = glob.glob(umain_file_pattern)

        dca_file_pattern = os.path.join(folder_path, f'{base_name}*EVM.hdf5')
        dca_files = glob.glob(dca_file_pattern)
        if ppg_files and novelda_files and umain_files and dca_files:
            ppg.append(ppg_files[0])
            novelda.append(novelda_files[0])
            umain.append(umain_files[0])
            dca.append(dca_files[0])

        else:
            avi_files.remove(avi_file)
            print(f"Missing files for {avi_file}")
            continue

    pairs_train.append([avi_files,novelda,umain,dca, ppg])
    return pairs_train[0]


class VitalDataset:
    def __init__(self, folder_path, repeat='repeat'):
        self.folder_path = folder_path
        self.repeat = repeat
        self.person_path = None
        self.rgb_files = None
        self.novelda_files = None
        self.umain_files = None
        self.dca_files = None
        self.ppg_files = None
        self.ppg = None
        self.rgb = None
        self.novelda = None
        self.umain = None
        self.dca = None

    def get_sensor_filepath(self):
        '''
        get all sensor filepaths of 0.5m and "ideal" scenario
        '''
        self.person_path = get_avi_csv_pairs_person(folders_path=self.folder_path, repeat=self.repeat)
        # 5 files each sensor type
        self.rgb_files = self.person_path[0]
        self.novelda_files = self.person_path[1]
        self.umain_files = self.person_path[2]
        self.dca_files = self.person_path[3]
        self.ppg_files = self.person_path[4]

    def get_data(self):
        self.ppg = PPGProcessor(self.ppg_files).load_data()
        self.rgb = CameraProcessor(self.rgb_files).load_data()
        self.novelda = UWBProcessor(self.novelda_files, 'novelda').load_data()
        self.umain = UWBProcessor(self.umain_files, 'umain').load_data()
        self.dca = DCAProcessor(self.dca_files).load_data()

    def resample_sensor(self, sensor_list, ref_sample):
        return [
            resample(sensor, ref_sample, axis=0) if sensor.shape[0] != ref_sample else sensor
            for sensor in sensor_list
        ]

    def resample_Novelda(self):
        """
        resamples all sensors to match Novelda's FPS of 20
        """
        ref_sample = self.novelda[0].shape[0]  # Assume all Novelda samples have same shape

        # Apply resampling to all sensors in one step
        self.ppg = self.resample_sensor(self.ppg, ref_sample)
        self.rgb = self.resample_sensor(self.rgb, ref_sample)
        self.umain = self.resample_sensor(self.umain, ref_sample)
        self.dca = self.resample_sensor(self.dca, ref_sample)

    def drop(self, sensor_list):
        return [sensor_signal[10:-10] for sensor_signal in sensor_list]

    def drop_noise(self):
        '''
        uwb radar use remove clutter, which use convolutional opetator with window=20, leading to first 10 and last 10 frames not valid
        '''
        self.ppg = self.drop(self.ppg)
        self.rgb = self.drop(self.rgb)
        self.novelda = self.drop(self.novelda)
        self.umain = self.drop(self.umain)
        self.dca = self.drop(self.dca)

    def stack(self, data, window, slide):
        stacked_data = []
        num_slide = (data.shape[0] - window) // slide + 1
        for i in range(num_slide):
            stacked_data.append(data[i*slide:i*slide+window])
        return np.array(stacked_data)

    def stack_sensor(self, sensor_list, window, slide):
        return [
            self.stack(sensor, window, slide) if sensor.shape[0] > window else sensor
            for sensor in sensor_list
        ]

    def stack_sample(self, window=100, slide=11):
        '''
        stack frames along time axis with window=100, containing 4-6 heart beats
        '''
        self.ppg = self.stack_sensor(self.ppg, window, slide)
        self.rgb = self.stack_sensor(self.rgb, window, slide)
        self.novelda = self.stack_sensor(self.novelda, window, slide)
        self.umain = self.stack_sensor(self.umain, window, slide)
        self.dca = self.stack_sensor(self.dca, window, slide)

    def convert_float32(self):
        self.ppg = np.array(self.ppg, dtype=np.float32)
        self.rgb = np.array(self.rgb, dtype=np.float32)
        self.novelda = np.array(self.novelda, dtype=np.float32)
        self.umain = np.array(self.umain, dtype=np.float32)
        self.dca = np.array(self.dca, dtype=np.float32)

    def load_data(self):
        self.get_sensor_filepath()
        print('Get data...')
        self.get_data()
        print('Resample...')
        self.resample_Novelda()
        print('Drop noise...')
        self.drop_noise()
        print('Stacking...')
        self.stack_sample()
        print('Convert to float32...')
        self.convert_float32()

        return [self.rgb, self.novelda, self.umain, self.dca, self.ppg]

#%%
# For Training
def get_data(data_dir):
    filenames = os.listdir(data_dir)

    # Store train/valid data in lists first
    train_data = {'rgb': [], 'novelda': [], 'umain': [], 'dca': [], 'ppg': []}
    valid_data = {'rgb': [], 'novelda': [], 'umain': [], 'dca': [], 'ppg': []}

    for filename in filenames:
        file_path = os.path.join(data_dir, filename)
        with h5py.File(file_path, 'r') as hf:
            # Read entire dataset once
            data_dict = {key: np.array(hf[key]) for key in train_data.keys()}

            i = np.random.randint(5)

            # Append first 4 repetitions to train set
            for key in train_data.keys():
                train_data[key].append(data_dict[key][i][:int(0.8*data_dict[key].shape[1])])  # First 4 repetitions

            # Append last repetition to validation set
            for key in valid_data.keys():
                valid_data[key].append(data_dict[key][i][int(0.8*data_dict[key].shape[1]):])  # Last repetition

    # Convert lists to numpy arrays (concatenating only once for efficiency)
    for key in train_data:
        train_data[key] = np.concatenate(train_data[key], axis=0)
        valid_data[key] = np.concatenate(valid_data[key], axis=0)

    # Compute train min/max values **once** for normalization
    train_min = {key: np.min(train_data[key], axis=0, keepdims=True) for key in train_data}
    train_max = {key: np.max(train_data[key], axis=0, keepdims=True) for key in train_data}

    # Apply Min-Max Scaling (avoid division by zero)
    for key in train_data:
        denom = train_max[key] - train_min[key]
        denom[denom == 0] = 1  # Prevent division by zero
        train_data[key] = (train_data[key] - train_min[key]) / denom

    for key in valid_data:
        denom = train_max[key] - train_min[key]
        denom[denom == 0] = 1  # Prevent division by zero
        valid_data[key] = (valid_data[key] - train_min[key]) / denom  # Use train min/max

    return (
        train_data['rgb'], train_data['novelda'], train_data['umain'], train_data['dca'], train_data['ppg'],
        valid_data['rgb'], valid_data['novelda'], valid_data['umain'], valid_data['dca'], valid_data['ppg']
    )


class MultimodalVitalDataset(Dataset):
    def __init__(self, rgb_data, novelda_data, umain_data, dca_data, ppg_data):
        self.rgb_data = rgb_data
        self.novelda_data = novelda_data
        self.umain_data = umain_data
        self.dca_data = dca_data
        self.ppg_data = ppg_data

    def __len__(self):
        return len(self.ppg_data)

    def __getitem__(self, idx):
        rgb = torch.tensor(self.rgb_data[idx], dtype=torch.float32).permute(0, 3, 1, 2)     # (100, 3, 80, 80)
        novelda = torch.tensor(self.novelda_data[idx], dtype=torch.float32)                 # (100, 90)
        umain = torch.tensor(self.umain_data[idx], dtype=torch.float32)                     # (100, 30)
        dca = torch.tensor(self.dca_data[idx], dtype=torch.float32)                         # (100, 8, 20, 128)
        ppg = torch.tensor(self.ppg_data[idx], dtype=torch.float32)                         # (100,)

        return (rgb, novelda, umain, dca), ppg  # Inputs and Ground Truth
    

#%%
# Test
if __name__ == "__main__":
    data_dir = './dataset/'
    save_dir = './h5_dataset/'
    names = ['Minh']

    for name in names:
        start = time.time()
        print('/'*24)
        print(name)
        folder_path = data_dir + name
        save_path = save_dir + name + '_0.5_ideal.hdf5'

        dataset = VitalDataset(folder_path, repeat='repeat').load_data()
        with h5py.File(save_path, "w") as hf:
            hf.create_dataset("rgb", data=np.array(dataset[0], dtype=np.float32), compression="gzip")
            hf.create_dataset("novelda", data=np.array(dataset[1], dtype=np.float32), compression="gzip")
            hf.create_dataset("umain", data=np.array(dataset[2], dtype=np.float32), compression="gzip")
            hf.create_dataset("dca", data=np.array(dataset[3], dtype=np.float32), compression="gzip")
            hf.create_dataset("ppg", data=np.array(dataset[4], dtype=np.float32), compression="gzip")

        end = time.time()
        file_size = os.path.getsize(save_path)
        print(f"HDF5 File Size: {file_size / (1024 * 1024 * 1024):.2f} GB")
        print(f"Time taken: {end - start:.2f} seconds")