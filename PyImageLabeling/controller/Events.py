from PyQt6.QtWidgets import QMessageBox
from PyQt6.QtCore import QObject, QEvent, Qt





class eventEater(QObject):
    def __init__(self, controler, view, model):
        super().__init__()
        self.controler = controler
        self.view = view
        self.model = model

    def set_model(self, model):
        self.model = model

    def eventFilter(self, event):
        try:
            event_type = event.type()
        except RecursionError:
            return False

        pending = getattr(self.controler, "ml_review_pending", None)
        if pending is not None and pending():
            return self._review_event(event)

        if event.type() == QEvent.Type.GraphicsSceneMousePress and event.button() == Qt.MouseButton.LeftButton:
            if self.model.checked_button == "zoom_plus":
                self.model.start_zoom_plus()
            elif self.model.checked_button == "zoom_minus":
                self.model.start_zoom_minus()
            elif self.model.checked_button == "move_image":
                self.model.start_move_tool(event)
            elif self.model.checked_button == "paint_brush":
                self.model.start_paint_brush(event.scenePos())
            elif self.model.checked_button == "magic_pen":
                self.model.start_magic_pen(event.scenePos())
            elif self.model.checked_button == "change_label":
                self.model.start_change_label(event.scenePos())
            elif self.model.checked_button == "contour_filling":
                # Fill the contour clicked
                self.model.fill_contour(event.scenePos())
            elif self.model.checked_button == "eraser":
                self.model.start_eraser(event.scenePos())
            elif self.model.checked_button == "rectangle":
                self.model.start_rectangle_tool(event.scenePos())
            elif self.model.checked_button == "polygon":
                self.model.start_polygon_tool(event.scenePos())
            elif self.model.checked_button == "ellipse":
                self.model.start_ellipse_tool(event.scenePos())
            elif self.model.checked_button == "sam_assist":
                self.model.sam_start_box(event.scenePos())

        elif event.type() == QEvent.Type.GraphicsSceneMouseMove and event.buttons() == Qt.MouseButton.LeftButton: 
            if self.model.checked_button == "paint_brush":
                self.model.move_paint_brush(event.scenePos())
            elif self.model.checked_button == "move_image":
                self.model.move_move_tool(event)
            elif self.model.checked_button == "eraser":
                self.model.move_eraser(event.scenePos())
            elif self.model.checked_button == "rectangle":
                self.model.move_rectangle_tool(event.scenePos())
            elif self.model.checked_button == "polygon":
                self.model.move_polygon_tool(event.scenePos())
            elif self.model.checked_button == "ellipse":
                self.model.move_ellipse_tool(event.scenePos())
            elif self.model.checked_button == "sam_assist":
                self.model.sam_move_box(event.scenePos())
                
        elif event.type() == QEvent.Type.GraphicsSceneMouseRelease and event.button() == Qt.MouseButton.LeftButton: 
            if self.model.checked_button == "paint_brush":
                self.model.end_paint_brush(event.scenePos())
            elif self.model.checked_button == "move_image":
                self.model.end_move_tool()
            elif self.model.checked_button == "contour_filling":
                self.model.end_contour_filling()
            elif self.model.checked_button == "magic_pen":
                
                self.view.zoomable_graphics_view.change_cursor("magic")
            elif self.model.checked_button == "eraser":
                self.model.end_eraser()
            elif self.model.checked_button == "rectangle":
                self.model.end_rectangle_tool()
            elif self.model.checked_button == "ellipse":
                self.model.end_ellipse_tool()
            elif self.model.checked_button == "sam_assist":
                was_box = self.model.sam_end_box(event.scenePos())
                if not was_box:
                    mods = event.modifiers() if hasattr(event, "modifiers") else None
                    neg = False
                    try:
                        neg = bool(mods & (Qt.KeyboardModifier.ShiftModifier
                                           | Qt.KeyboardModifier.ControlModifier))
                    except Exception:
                        pass
                    self.model.start_sam_assist(event.scenePos(), is_negative=neg)

        elif event.type() == QEvent.Type.GraphicsSceneMousePress and event.button() == Qt.MouseButton.RightButton:
            if self.model.checked_button == "sam_assist":
                self.model.start_sam_assist(event.scenePos(), is_negative=True)
                return True
            if self.model.checked_button == "rectangle":
                self.model.clear_rectangle()
            if self.model.checked_button == "polygon":
                self.model.clear_polygon()
            if self.model.checked_button == "ellipse":
                self.model.clear_ellipse()
                
        
        #MouseButton.MiddleButton: move tool
        elif event.type() == QEvent.Type.GraphicsSceneMousePress and event.button() == Qt.MouseButton.MiddleButton:
            self.model.start_move_tool(event)
        elif event.type() == QEvent.Type.GraphicsSceneMouseMove:
            self.model.move_move_tool(event)
        elif event.type() == QEvent.Type.GraphicsSceneMouseRelease and event.button() == Qt.MouseButton.MiddleButton:
            self.model.end_move_tool()

        #MouseButton.MiddleButton: zoom tool
        elif event.type() == QEvent.Type.Wheel and self.model.move_tool_activation == False:
            if hasattr(self.view, 'zoomable_graphics_view'):
                self.view.zoomable_graphics_view.wheelEvent(event)
        return True

        
    def _review_event(self, event):
        """A prediction waits for Accept / Reject: the image only moves
        (left or middle button) and zooms (wheel), whatever the tool."""
        kind = event.type()
        drag = (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton)
        if kind == QEvent.Type.GraphicsSceneMousePress and \
                event.button() in drag:
            self.model.start_move_tool(event)
        elif kind == QEvent.Type.GraphicsSceneMouseMove:
            self.model.move_move_tool(event)
        elif kind == QEvent.Type.GraphicsSceneMouseRelease and \
                event.button() in drag:
            if self.model.move_tool_activation:
                self.model.end_move_tool()
        elif kind == QEvent.Type.Wheel and \
                self.model.move_tool_activation is False:
            if hasattr(self.view, 'zoomable_graphics_view'):
                self.view.zoomable_graphics_view.wheelEvent(event)
        return True


class Events:
    def __init__(self):
        self.view = None
        self.model = None
        self.event_eater = None

    def set_view(self, view):
        self.view = view
        self.event_eater = eventEater(self, self.view, self.model)

    def set_model(self, model):
        self.model = model
        self.event_eater.set_model(model)

    def all_events(self, event_name):
        """Single hook every action funnels through (extension point)."""
        try:
            from PyImageLabeling.model.SAM.debug_log import log_state
            log_state(f"action: {event_name}")
        except Exception:
            pass

    def desactivate_buttons_labeling_image_bar(self, event_name):
        self.view.desactivate_buttons(event_name, [self.view.buttons_labeling_bar, self.view.buttons_image_bar])

    def error_message(self, title, text):
        msg_box = QMessageBox(self.view)
        for button in msg_box.buttons():
            button.setObjectName("dialog")
        msg_box.setObjectName("dialog")
        msg_box.setWindowTitle("Error: "+str(title))
        msg_box.setText(text)
        msg_box.exec()
        