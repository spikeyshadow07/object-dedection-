/**
 * Clearly separated prototype/reference metadata & dataset presets.
 * Live AI detection, tracking, kinematics, and config persistence use FastAPI endpoints.
 */
window.VISIONTRACK_SAMPLE_DATA = {
  pageMeta: {
    dashboard: {
      title: "Dashboard",
      subtitle: "System overview, active detections, and recent tracking runs",
    },
    upload: {
      title: "Video Upload",
      subtitle: "Upload MP4/AVI/MOV footage or select a sample dataset for YOLO11 analysis",
    },
    detection: {
      title: "Object Detection",
      subtitle: "YOLO11 multi-object bounding boxes, category counts, and threshold controls",
    },
    tracking: {
      title: "Object Tracking",
      subtitle: "Select and isolate a specific target ID in Orange with live motion vectors",
    },
    analysis: {
      title: "Movement Analysis",
      subtitle: "Per-frame X/Y displacement, pixel speed, orientation angle, and heading charts",
    },
    trajectory: {
      title: "Trajectory Visualization",
      subtitle: "2D spatial movement path, start/end markers, replay, and density heatmap",
    },
    reports: {
      title: "Reports & Evaluation",
      subtitle: "Tracking accuracy metrics, consistency graphs, and CSV/PDF export",
    },
    settings: {
      title: "Settings",
      subtitle: "Configure YOLO weights, ByteTrack/BoT-SORT, Re-ID, and kinematics parameters",
    },
  },

  datasets: {
    hangzhou: {
      name: "Hangzhou Intersection Traffic",
      src: "/static/demo.mp4",
      duration: "30.0 s",
      resolution: "640 × 360",
      fps: "25.0 FPS",
      hasRealVideo: true,
    },
    pedestrian: {
      name: "MOT17 Pedestrian Crossing (Profile)",
      src: "/static/demo.mp4",
      duration: "30.0 s",
      resolution: "640 × 360",
      fps: "25.0 FPS",
      hasRealVideo: true,
    },
    aerial: {
      name: "VisDrone Aerial Surveillance (Profile)",
      src: "/static/demo.mp4",
      duration: "30.0 s",
      resolution: "640 × 360",
      fps: "25.0 FPS",
      hasRealVideo: true,
    },
  },

  // Reference evaluation benchmark baseline (prototype reference, clearly labeled in UI)
  benchmarkReference: {
    mota: 86.4,
    idf1: 88.2,
    precision: 91.5,
    recall: 87.9,
  },

  initialNotifications: [
    {
      title: "YOLO11n + ByteTrack Engine Ready",
      detail: "Model weights yolo11n.pt loaded with FastAPI backend",
      time: "Just now",
    },
    {
      title: "Hangzhou Traffic Sample Pre-Indexed",
      detail: "750 frames · 29 unique tracked IDs available for instant inspection",
      time: "1m ago",
    },
    {
      title: "Evaluator Module Linked",
      detail: "MOTA, IDF1, Precision, Recall & IDSW metrics ready in Reports",
      time: "2m ago",
    },
  ],
};
