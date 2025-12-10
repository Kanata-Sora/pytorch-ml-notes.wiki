import torchvision.transforms as transforms
img_height, img_width = 80, 120
transform = transforms.Compose([transforms.ToTensor(), transforms.Resize((img_height, img_width))])
この部分は画像に対して行う前処理をまとめて定義している。ToTensor により画像をテンソル形式に変換し、Resize により全ての画像を指定した大きさに統一している。

labels = [1 if 'dog' in os.path.basename(file) else 0 for file in file_list]
ファイル名に dog が含まれているかどうかでラベルを作成している。dog を含むファイルには 1 を、それ以外には 0 を割り当てる。

class ImageDataset(Dataset):
PyTorch の Dataset を継承して独自のデータセットクラスを作成している。ファイルパスとラベルをセットで管理するための仕組みである。

def init(self, file_list, labels, transform=None):
画像ファイルの一覧、ラベル、そして前処理の transform を受け取り、内部に保存する初期化処理である。transform を None のままにしておくことで、前処理を行わない使い方もできるようにしている。

def getitem(self, index):
index 番目のデータを返すためのメソッド。PyTorch は Dataset を反復処理する際に、内部で index を増やしながらこのメソッドを自動的に呼び出す。これにより、画像とラベルを対応させた状態で順番に取り出すことができる。

img = Image.open(self.file_list[index])
index 番目の画像ファイルを読み込んでいる。

if self.transform is not None:
img = self.transform(img)
transform が指定されている場合のみ前処理を適用する。これにより柔軟に前処理の有無を切り替えられる。

label = self.labels[index]
画像と同じ位置にあるラベルを取得する。画像とラベルが常に対応していることが重要である。

return img, label
前処理済みの画像テンソルとラベルを一つのセットとして返す。

def len(self):
return len(self.labels)
データセットの全データ数を返す。for 文や DataLoader が反復処理の回数を決めるために必要となる。

image_dataset = ImageDataset(file_list, labels, transform)
定義したデータセットクラスにファイル一覧、ラベル、前処理を渡してインスタンスを作成している。

fig = plt.figure(figsize=(10, 6))
matplotlib で画像を並べて表示するためのキャンバスを作成している。

for i, example in enumerate(image_dataset):
データセットを順番に取り出している。この時、内部では getitem(i) が自動的に呼び出されている。example は画像とラベルのセットが入ったタプルである。

ax = fig.add_subplot(2, 3, i+1)
2 行 3 列の表示枠のうち、i+1 番目の位置に画像を配置している。

ax.set_xticks([]); ax.set_yticks([])
軸目盛りを非表示にして画像をきれいに見せる処理である。

ax.imshow(example[0].numpy().transpose((1,2,0)))
Tensor 形式の画像を表示している。Tensor は (チャンネル, 高さ, 幅) の順になっているため、imshow が扱えるように (高さ, 幅, チャンネル) に並べ替える必要がある。transpose((1,2,0)) はこの順序を変更している。

ax.set_title(f'{example[1]}', size=15)
画像の上にラベルを表示している。example[1] は 0 または 1 のラベルである。

plt.tight_layout()
複数の画像同士が重ならないようレイアウトを自動調整している。

plt.show()
最後に全ての画像を表示する。