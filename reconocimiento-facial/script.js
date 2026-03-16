const video = document.getElementById("video")

const detectedPeople = new Set()

let fpsCounter = 0
let lastTime = performance.now()

let faceMatcher

async function start() {

  // usar GPU para mayor velocidad
  await faceapi.tf.setBackend('webgl')
  await faceapi.tf.ready()

  await Promise.all([
    faceapi.nets.tinyFaceDetector.loadFromUri("models/tiny_face_detector"),
    faceapi.nets.faceLandmark68Net.loadFromUri("models/face_landmark_68"),
    faceapi.nets.faceRecognitionNet.loadFromUri("models/face_recognition")
  ])

  console.log("Modelos cargados")

  const labeledFaceDescriptors = await loadLabeledImages()

  faceMatcher = new faceapi.FaceMatcher(labeledFaceDescriptors,0.6)

  startVideo()
}

start()

function startVideo(){

navigator.mediaDevices.getUserMedia({
video:{width:1280,height:720}
})
.then(stream=>{
video.srcObject = stream
})
.catch(err=>{
console.error("Error con la cámara:",err)
alert("No se pudo activar la cámara.")
})

}

async function loadLabeledImages(){

const labels = ["Anthony"]

const labeledDescriptors = []

for(const label of labels){

const descriptions = []

try{

const img = await faceapi.fetchImage(`images/${label.toLowerCase()}.jpg`)

const detections = await faceapi
.detectSingleFace(img,new faceapi.TinyFaceDetectorOptions({
inputSize:416,
scoreThreshold:0.5
}))
.withFaceLandmarks()
.withFaceDescriptor()

if(!detections){
console.log("No se detectó rostro en:",label)
continue
}

descriptions.push(detections.descriptor)

labeledDescriptors.push(
new faceapi.LabeledFaceDescriptors(label,descriptions)
)

}catch(err){
console.log("Error cargando imagen:",err)
}

}

return labeledDescriptors

}

function logDetection(name){

if(name === "unknown") return
if(detectedPeople.has(name)) return

detectedPeople.add(name)

const log = document.getElementById("log")
if(!log) return

const time = new Date().toLocaleTimeString()

const entry = document.createElement("div")
entry.innerText = `${name} detectado - ${time}`

log.prepend(entry)

}

function updateFPS(){

fpsCounter++

const now = performance.now()

if(now-lastTime>=1000){

const fps = fpsCounter

const fpsElement = document.getElementById("fps")

if(fpsElement){
fpsElement.innerText=`FPS: ${fps}`
}

fpsCounter=0
lastTime=now

}

}

function capture(){

const canvas = document.createElement("canvas")

canvas.width = video.videoWidth
canvas.height = video.videoHeight

const ctx = canvas.getContext("2d")

ctx.drawImage(video,0,0)

const link = document.createElement("a")

link.download="captura.png"
link.href=canvas.toDataURL()

link.click()

}

video.addEventListener("play",()=>{

const canvas = faceapi.createCanvasFromMedia(video)

const container = video.parentElement
container.append(canvas)

canvas.style.position="absolute"
canvas.style.top="0"
canvas.style.left="0"

const displaySize={
width:video.offsetWidth,
height:video.offsetHeight
}

canvas.width=displaySize.width
canvas.height=displaySize.height

faceapi.matchDimensions(canvas,displaySize)

const options = new faceapi.TinyFaceDetectorOptions({
inputSize:416,
scoreThreshold:0.5
})

async function detect(){

const detections = await faceapi
.detectAllFaces(video,options)
.withFaceLandmarks()
.withFaceDescriptors()

const resized = faceapi.resizeResults(detections,displaySize)

const ctx = canvas.getContext("2d")

ctx.clearRect(0,0,canvas.width,canvas.height)

resized.forEach((detection,i)=>{

const result = faceMatcher.findBestMatch(
detections[i].descriptor
)

const box = detection.detection.box

ctx.strokeStyle="#00ff88"
ctx.lineWidth=2

ctx.strokeRect(
box.x,
box.y,
box.width,
box.height
)

ctx.fillStyle="#00ff88"
ctx.font="16px Segoe UI"

ctx.fillText(
result.toString(),
box.x,
box.y-6
)

logDetection(result.label)

})

updateFPS()

requestAnimationFrame(detect)

}

detect()

})