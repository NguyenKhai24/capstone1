import h5py
import pandas as pd
import cv2
# import copy
# import fnmatch
import matplotlib.pyplot as plt
import numpy as np
# import numpy.matlib
from numpy.fft import fftshift, fft
# import scipy
from scipy.signal import lfilter, firwin
# from scipy import signal
from scipy.signal import resample
# from math import pi
# import random
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
import os
import glob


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


class PPGProcessor:
    '''
    Get PPG signal after BPF within 0.5 - 2Hz
    Output shape: (15 300,)
    '''

    def __init__(self, ppg_files, band_pass=[0.5, 2]):
        self.ppg_files = ppg_files
        self.high_pass = band_pass[0]
        self.low_pass = band_pass[1]

    def filter_ppg(self, file):
        ppg_raw = np.array(pd.read_csv(file))
        fps = ppg_raw.shape[0] / 60
        # print(fps)
        fl = self.high_pass / (fps / 2)
        fh = self.low_pass / (fps / 2)
        ppg_bpf = BPF(ppg_raw[:,0], fl, fh, 32)

        return ppg_bpf

    def load_data(self):
        all_data = [self.filter_ppg(file) for file in self.ppg_files]
        return all_data
    

class CameraProcessor:
    '''
    Get RGB images of faces extracted by YoloV8, resize to 224x224
    Output shape: (1200, 224, 224, 3)
    '''

    def __init__(self, camera_files, size=(224,224)):
        self.camera_files = camera_files
        self.size = size
        model_path = hf_hub_download(repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt")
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

        # print(f'Total rgb frames: {total_frames_cam}')

        for i in range(total_frames_cam):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            _, frame = cap.read()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_extracted = rgb[y1:y2, x1:x2]
            face_extracted = cv2.resize(face_extracted, self.size)
            frames.append(face_extracted)

        cap.release()
        return np.array(frames)

    def load_data(self):

        all_data = [self.extract_face(file) for file in self.camera_files]
        return all_data


class UWBProcessor:
    '''
    Get Novelda and UMAIN signals, after removing clutter, limiting range to 30cm around person location
    Output shape: Novelda (1200, 90), UMAIN (1200, 30)
    '''

    def __init__(self, uwb_files, radar_name):
        self.uwb_files = uwb_files
        self.D = 45 if radar_name == 'novelda' else 15  # 30cm around person location

    def locate_person(self, file):
        uwb_raw = np.array(pd.read_csv(file))
        L = uwb_raw.shape[1]
        uwb_remove_clutter, max_std_idx = remov_clutter(uwb_raw, window=20)
        ids, idn = limit_range(max_std_idx, self.D, L)
        uwb_person = uwb_remove_clutter[:,ids:idn]

        return uwb_person

    def load_data(self):
        all_data = [self.locate_person(file) for file in self.uwb_files]
        return all_data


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
    

class DCAProcessor:
    '''
    Get DCA signals, after removing clutter, limiting range around person location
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
                max_std_velo = np.argmax(np.std(dca_[frame_chosen], axis=0))
                range_min, range_max = limit_range(max_std_range, self.D, self.Ns)

                dca_person.append(dca_[:, range_min:range_max, :])

        return np.array(dca_person).transpose(1, 0, 2, 3)

    def load_data(self):
        all_data = [self.locate_person(file) for file in self.dca_files]
        return all_data
    


# a person
def get_avi_csv_pairs_person(folders_path, range=0.5, scenario='ideal', repeat='repeat1'):
    '''
    scenario: "ideal", "phonecam0"....
    '''

    pairs_train = []
    # i = -1
    ppg=[]
    novelda=[]
    umain=[]
    dca=[]

    folder_path =folders_path
    avi_files = [f for f in glob.glob(os.path.join(folder_path, '*_rgb.avi')) if scenario in f and str(range) in f and repeat in f]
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
            if ppg_files:
                ppg.append(ppg_files[0])
                novelda.append(novelda_files[0])
                umain.append(umain_files[0])
                dca.append(dca_files[0])

    pairs_train.append([avi_files,novelda,umain,dca, ppg])
    return pairs_train


class VitalDataset:
    def __init__(self, folder_path):
        self.folder_path = folder_path

    def get_sensor_filepath(self):
        self.person_path = get_avi_csv_pairs_person(self.folder_path)[0] if self.folder_path else None
        # print(self.person_path)
        self.rgb_files = self.person_path[0]
        self.novelda_files = self.person_path[1]
        self.umain_files = self.person_path[2]
        self.dca_files = self.person_path[3]
        self.ppg_files = self.person_path[4]


    def get_data(self):
        print('get ppg')
        self.ppg_prepare = PPGProcessor(self.ppg_files).load_data()
        print('get rgb')
        self.rgb_prepare = CameraProcessor(self.rgb_files).load_data()
        print('get novelda')
        self.novelda_prepare = UWBProcessor(self.novelda_files, 'novelda').load_data()
        print('get umain')
        self.umain_prepare = UWBProcessor(self.umain_files, 'umain').load_data()
        print('get dca')
        self.dca_prepare = DCAProcessor(self.dca_files).load_data()


    def resample_Novelda(self):
        """
        resamples all sensors to match Novelda's FPS of 20
        """
        ref_sample = self.novelda_prepare[0].shape[0]  # Assume all Novelda samples have same shape

        def resample_sensor(sensor_list, sensor_name):
            return [
                resample(sensor, ref_sample, axis=0) if sensor.shape[0] != ref_sample else sensor
                for sensor in sensor_list
            ]

        # Apply resampling to all sensors in one step
        self.ppg_prepare = resample_sensor(self.ppg_prepare, "PPG")
        self.rgb_prepare = resample_sensor(self.rgb_prepare, "RGB Camera")
        self.umain_prepare = resample_sensor(self.umain_prepare, "UMain UWB")
        self.dca_prepare = resample_sensor(self.dca_prepare, "DCA UWB")


    def load_data(self):
        self.get_sensor_filepath()
        print('Get data...')
        self.get_data()
        print('Resample...')
        self.resample_Novelda()

        return [self.rgb_prepare, self.novelda_prepare, self.umain_prepare, self.dca_prepare, self.ppg_prepare]
    

if __name__ == '__main__':
    data_dir ='/content/mountSP/ICS_Lab/VitalSignal_dataset'
    folder_path = data_dir + "/BaLong"
    check = VitalDataset(folder_path).load_data()